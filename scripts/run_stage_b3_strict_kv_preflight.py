#!/usr/bin/env python3
"""Run the sealed Stage B.3 strict-KV GPU preflight with two durable workers."""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import socket
import time
import traceback
from typing import Mapping, Sequence

from scripts import strict_kv_pilot_runtime as durability
from src.stage_b3.runtime_artifact_consumer import (
    CONDITION_ORDER,
    EXPECTED_POLICIES,
    FrozenTokenArtifactTokenizer,
    RuntimeContractError,
    dry_run_artifact_consumer,
    load_logical_artifact,
    plan_resume,
    read_json,
    read_jsonl,
    sha256_file,
    verify_runtime_manifest_seal,
)


class StageB3RuntimeError(RuntimeError):
    """Raised when Stage B.3 cannot preserve its immutable runtime contract."""


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--workers", type=int, choices=(2,), default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--heartbeat-seconds", type=float, default=30.0)
    parser.add_argument("--shared-prefill", choices=("off",), default="off")
    return parser.parse_args(argv)


def _visible_devices(worker_count: int) -> list[str]:
    values = [value.strip() for value in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if value.strip()]
    if len(values) != worker_count or len(set(values)) != worker_count:
        raise StageB3RuntimeError(
            f"Stage B.3 requires exactly {worker_count} distinct Slurm-assigned GPUs; visible={values}"
        )
    return values


def _record_paths(output_root: Path) -> list[Path]:
    return [output_root / "workers" / f"worker_{worker_id}" / "records.jsonl" for worker_id in (0, 1)]


def _failure_paths(output_root: Path) -> list[Path]:
    return [output_root / "workers" / f"worker_{worker_id}" / "failures.jsonl" for worker_id in (0, 1)]


def _load_existing(output_root: Path) -> list[dict]:
    rows: list[dict] = []
    seen: set[str] = set()
    for path in _record_paths(output_root):
        values, partial = durability.scan_jsonl(path, allow_incomplete_tail=False)
        if partial is not None:
            raise StageB3RuntimeError(f"unrecovered incomplete record tail: {path}")
        for row in values:
            key = str(row.get("execution_key", ""))
            if not key or key in seen:
                raise StageB3RuntimeError(f"duplicate or empty persisted execution key: {key}")
            seen.add(key)
            rows.append(row)
    return rows


def _load_failures(output_root: Path) -> list[dict]:
    rows: list[dict] = []
    for path in _failure_paths(output_root):
        values, _ = durability.scan_jsonl(path, allow_incomplete_tail=True)
        rows.extend(values)
    return rows


def _safe_cuda_memory(torch_module) -> dict:
    try:
        return {
            "available": bool(torch_module.cuda.is_available()),
            "current_device": int(torch_module.cuda.current_device()),
            "allocated_mb": round(torch_module.cuda.memory_allocated() / (1024 * 1024), 2),
            "reserved_mb": round(torch_module.cuda.memory_reserved() / (1024 * 1024), 2),
            "peak_allocated_mb": round(torch_module.cuda.max_memory_allocated() / (1024 * 1024), 2),
        }
    except Exception as exc:
        return {"warning": f"{type(exc).__name__}: {exc}"}


def _parse_and_metric(logical: Mapping[str, object], raw: str) -> dict:
    from src.data.lamp_loader import task_type
    from src.evaluation.lamp_eval import _score
    from src.evaluation.metrics import main_metric, metric_direction, parse_prediction

    task = str(logical["task"])
    kind = task_type(task)
    parser_error = None
    try:
        parsed = parse_prediction(raw, task) if kind in {"classification", "rating_regression"} else raw
        parser_execution_status = "PASS"
    except Exception as exc:
        parsed = ""
        parser_execution_status = "ERROR"
        parser_error = f"{type(exc).__name__}: {exc}"
    allowed = list(logical.get("allowed_labels") or [])
    if parser_execution_status != "PASS":
        validity = "parser_execution_error"
    elif kind in {"classification", "rating_regression"} and parsed not in allowed:
        validity = "parsed_but_invalid_prediction"
    elif kind in {"classification", "rating_regression"}:
        gold_parsed = parse_prediction(str(logical["gold_reference_value"]), task)
        validity = "valid_and_correct_prediction" if parsed == gold_parsed else "valid_but_incorrect_prediction"
    elif not str(parsed).strip():
        validity = "parsed_but_invalid_prediction"
    else:
        validity = "valid_open_generation"
    metric_name = main_metric(kind)
    metric_value = None
    if parser_execution_status == "PASS":
        values = _score(task, kind, [raw], [str(logical["gold_reference_value"])])
        if values.get(metric_name) is not None:
            metric_value = float(values[metric_name])
    return {
        "raw_generated_text": raw,
        "parsed_prediction": parsed,
        "parser_execution_status": parser_execution_status,
        "parser_error": parser_error,
        "prediction_validity_status": validity,
        "metric": metric_name,
        "metric_direction": metric_direction(metric_name),
        "metric_contribution": metric_value,
    }


def _validate_result(policy: str, result) -> None:
    checks = dict(result.policy_checks)
    if policy == EXPECTED_POLICIES[1]:
        required = ("cache_length_within_budget", "position_plan_valid")
        if not all(bool(checks.get(name)) for name in required):
            raise StageB3RuntimeError(f"StreamingLLM invariant violation: {checks}")
        if checks.get("sink_retention_rate") != 1.0 or checks.get("recent_retention_rate") != 1.0:
            raise StageB3RuntimeError(f"StreamingLLM retention violation: {checks}")
    if policy == EXPECTED_POLICIES[2]:
        required = (
            "cache_length_within_budget", "attention_score_nonempty", "attention_score_finite",
            "attention_score_nonzero", "attention_score_has_variance", "paper_style_prefill_valid",
        )
        if checks.get("compression_triggered"):
            required += ("heavy_selection_not_zero_tie",)
        if not all(bool(checks.get(name)) for name in required):
            raise StageB3RuntimeError(f"H2O score/cache/prefill invariant violation: {checks}")
        if checks.get("h2o_prefill_mode") != "paper_style_full_prompt" or checks.get("h2o_prefill_fallback_used"):
            raise StageB3RuntimeError(f"H2O prefill-mode violation: {checks}")


def _cache_summary(result, policy: str) -> dict:
    snapshot = dict(result.cache_snapshot)
    checks = dict(result.policy_checks)
    return {
        "policy": policy,
        "retained_length": int(snapshot.get("retained_length", 0)),
        "eviction_count": int(snapshot.get("eviction_count", 0)),
        "compression_triggered": bool(checks.get("compression_triggered", False)),
        "cache_length_within_budget": bool(checks.get("cache_length_within_budget", policy == EXPECTED_POLICIES[0])),
        "h2o_prefill_mode": checks.get("h2o_prefill_mode"),
        "h2o_prefill_complete": checks.get("h2o_prefill_complete"),
        "h2o_prefill_fallback_used": checks.get("h2o_prefill_fallback_used"),
        "streaming_sink_retention_rate": checks.get("sink_retention_rate"),
        "streaming_recent_retention_rate": checks.get("recent_retention_rate"),
        "position_plan_valid": checks.get("position_plan_valid"),
    }


def _write_trace(output_root: Path, condition: Mapping[str, object], result) -> Path:
    trace_path = output_root / "records" / "traces" / f"{condition['execution_key'].replace(':', '_')}.json"
    durability.atomic_write_json(trace_path, {
        "execution_key": condition["execution_key"],
        "logical_unit_id": condition["logical_unit_id"],
        "policy_name": condition["policy_name"],
        "prompt_token_ids": result.prompt_token_ids,
        "generated_token_ids": result.generated_token_ids,
        "generation_steps": result.generation_steps,
        "cache_snapshot": result.cache_snapshot,
        "policy_checks": result.policy_checks,
        "runtime_stats": result.runtime_stats,
    })
    return trace_path


def _build_record(
    output_root: Path,
    logical: Mapping[str, object],
    condition: Mapping[str, object],
    result,
    strict_full: Mapping[str, object] | None,
    worker_id: int,
    assigned_device: str,
) -> dict:
    _validate_result(str(condition["policy_name"]), result)
    parsed = _parse_and_metric(logical, result.decoded_text)
    trace_path = _write_trace(output_root, condition, result)
    strict_generated = list(strict_full.get("generated_token_ids") or []) if strict_full else list(result.generated_token_ids)
    candidate_generated = list(result.generated_token_ids)
    divergence = next(
        (index for index, values in enumerate(zip(strict_generated, candidate_generated)) if values[0] != values[1]),
        None,
    )
    if divergence is None and len(strict_generated) != len(candidate_generated):
        divergence = min(len(strict_generated), len(candidate_generated))
    return {
        "schema_version": 1,
        "record_committed_at_utc": durability.utc_now(),
        "completion_status": "completed_success",
        "runtime_contract_id": condition["runtime_contract_id"],
        "execution_key": condition["execution_key"],
        "logical_unit_id": condition["logical_unit_id"],
        "task": condition["task"],
        "method": condition["method"],
        "prompt_method": condition["method"],
        "sample_id": condition["sample_id"],
        "sample_key": condition["logical_unit_id"],
        "condition_name": condition["condition_name"],
        "policy_name": condition["policy_name"],
        "policy": condition["policy_name"],
        "strict_full_reference_key": condition["strict_full_reference_key"],
        "kv_budget": condition["kv_budget"],
        "budget": "full" if condition["kv_budget"] is None else int(condition["kv_budget"]),
        "shared_prefill": False,
        "shared_prefill_mode": "off",
        "prefill_mode": condition["prefill_mode"],
        "policy_configuration_sha256": condition["policy_configuration_sha256"],
        "dependency_artifact_id": condition["dependency_artifact_id"],
        "dependency_sha256": condition["dependency_sha256"],
        "prompt_artifact_id": condition["prompt_artifact_id"],
        "prompt_sha256": condition["prompt_text_sha256"],
        "prompt_text_sha256": condition["prompt_text_sha256"],
        "token_artifact_id": condition["token_artifact_id"],
        "token_ids_sha256": condition["token_ids_sha256"],
        "prompt_token_ids": list(result.prompt_token_ids),
        "prompt_token_count": len(result.prompt_token_ids),
        "generation_config_hash": condition["generation_config_sha256"],
        "generation_config_sha256": condition["generation_config_sha256"],
        "gold_reference_id": condition["gold_reference_id"],
        "parser_name": condition["parser_name"],
        "parser_sha256": condition["parser_sha256"],
        "metric_sha256": condition["metric_sha256"],
        "model_identifier": condition["model_identifier"],
        "tokenizer_identifier": condition["tokenizer_identifier"],
        "chat_template_sha256": condition["chat_template_sha256"],
        "generated_token_ids": candidate_generated,
        "generated_token_count": len(candidate_generated),
        "strict_full_generated_token_exact_match": divergence is None,
        "first_divergent_generated_token": divergence,
        "worker_id": worker_id,
        "assigned_slurm_cuda_device": assigned_device,
        "worker_local_cuda_device": "cuda:0",
        "backend": "strict_qwen_tokenwise_sdpa",
        "fallback": False,
        "cache": _cache_summary(result, str(condition["policy_name"])),
        "policy_checks": result.policy_checks,
        "runtime_stats": result.runtime_stats,
        "trace_path": str(trace_path.resolve()),
        **parsed,
    }


def _policy_kwargs(condition: Mapping[str, object], token_ids: Sequence[int]) -> dict:
    policy = str(condition["policy_name"])
    kwargs = {
        "kv_budget": int(condition["backend_kv_budget_argument"]),
        "expected_prompt_token_ids": list(token_ids),
    }
    config = dict(condition["policy_configuration"])
    if policy == EXPECTED_POLICIES[1]:
        kwargs["sink_size"] = int(config["sink_size"])
    if policy == EXPECTED_POLICIES[2]:
        kwargs.update({
            "heavy_budget": int(config["heavy_budget"]),
            "recent_budget": int(config["recent_budget"]),
            "h2o_prefill_mode": str(condition["prefill_mode"]),
            "allow_legacy_h2o_prefill": False,
            "record_retained_positions": bool(config["record_retained_positions"]),
        })
    return kwargs


def _failure(condition: Mapping[str, object], worker_id: int, exc: Exception, *, blocked_by: str | None = None) -> dict:
    return {
        "timestamp_utc": durability.utc_now(),
        "status": "infrastructure_exception" if blocked_by is None else "blocked_by_strict_full_failure",
        "execution_key": condition["execution_key"],
        "logical_unit_id": condition["logical_unit_id"],
        "policy_name": condition["policy_name"],
        "worker_id": worker_id,
        "blocked_by": blocked_by,
        "error_type": type(exc).__name__,
        "error": str(exc),
        "traceback": traceback.format_exc() if blocked_by is None else None,
    }


def _worker_main(
    worker_id: int,
    assigned_device: str,
    output_root_text: str,
    existing_rows: Sequence[dict],
    heartbeat_seconds: float,
    event_queue,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = assigned_device
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    output_root = Path(output_root_text)
    worker_dir = output_root / "workers" / f"worker_{worker_id}"
    record_path = worker_dir / "records.jsonl"
    failure_path = worker_dir / "failures.jsonl"
    worker_progress_path = worker_dir / "progress.json"
    heartbeat_path = output_root / "heartbeat" / f"worker_{worker_id}.json"
    heartbeat = None
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from src.kv.strict_backend.generation_loop import StrictQwenGenerationBackend
        from src.utils.seed import set_seed

        set_seed(42)
        contract = read_json(output_root / "runtime_contract/runtime_contract.json")
        logical_rows = [
            row for row in read_jsonl(output_root / "runtime_contract/runtime_logical_unit_manifest.jsonl")
            if int(row["worker_id"]) == worker_id
        ]
        condition_rows = read_jsonl(output_root / "runtime_contract/runtime_condition_manifest.jsonl")
        condition_by_logical: dict[str, list[dict]] = {}
        for logical in logical_rows:
            rows = [row for row in condition_rows if row["logical_unit_id"] == logical["logical_unit_id"]]
            condition_by_logical[str(logical["logical_unit_id"])] = sorted(rows, key=lambda row: CONDITION_ORDER[row["policy_name"]])
        existing = {str(row["execution_key"]): dict(row) for row in existing_rows}
        expected_records = len(logical_rows) * 3
        completed = sum(
            1 for row in existing_rows
            if int(row.get("worker_id", -1)) == worker_id
        )
        heartbeat = durability.HeartbeatWriter(
            heartbeat_path,
            {
                "status": "STARTING",
                "worker_id": worker_id,
                "assigned_slurm_cuda_device": assigned_device,
                "worker_local_cuda_device": "cuda:0",
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "expected_logical_units": len(logical_rows),
                "expected_records": expected_records,
                "completed_records": completed,
                "shared_prefill": False,
            },
            interval_seconds=heartbeat_seconds,
            memory_provider=lambda: _safe_cuda_memory(torch),
        )
        heartbeat.start()
        heartbeat.update(status="RUNNING", stage="model_load")
        model_path = str(logical_rows[0]["model_path"])
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="sdpa",
            local_files_only=True,
            trust_remote_code=True,
        ).eval()
        if str(getattr(model.config, "_attn_implementation", "")).lower() != "sdpa":
            raise StageB3RuntimeError("Stage B.3 strict backend requires SDPA")
        token_adapter = FrozenTokenArtifactTokenizer(tokenizer)
        backend = StrictQwenGenerationBackend(
            model,
            token_adapter,
            max_new_tokens=int(contract["generation_config"]["max_new_tokens"]),
            top_k=int(contract["generation_config"]["top_k_logits"]),
        )
        durability.atomic_write_json(worker_dir / "worker_runtime.json", {
            "worker_id": worker_id,
            "assigned_slurm_cuda_device": assigned_device,
            "worker_local_cuda_device": "cuda:0",
            "hostname": socket.gethostname(),
            "pid": os.getpid(),
            "logical_unit_count": len(logical_rows),
            "expected_record_count": expected_records,
            "shared_prefill": False,
            "model_path": model_path,
        })

        for logical_index, logical in enumerate(sorted(logical_rows, key=lambda row: int(row["worker_order"]))):
            artifacts = load_logical_artifact(logical)
            token_adapter.bind(
                prompt=artifacts["prompt"],
                token_ids=artifacts["token_ids"],
                rendered_prompt_sha256=str(logical["rendered_chat_prompt_sha256"]),
            )
            rows = condition_by_logical[str(logical["logical_unit_id"])]
            strict_condition = rows[0]
            strict_full = existing.get(str(strict_condition["execution_key"]))
            strict_failed = False
            for condition in rows:
                execution_key = str(condition["execution_key"])
                heartbeat.update(
                    status="RUNNING",
                    stage="generation",
                    logical_unit_id=logical["logical_unit_id"],
                    logical_unit_index=logical_index,
                    policy_name=condition["policy_name"],
                    completed_records=completed,
                )
                if execution_key in existing:
                    if condition["policy_name"] == EXPECTED_POLICIES[0]:
                        strict_full = existing[execution_key]
                    continue
                if condition["policy_name"] != EXPECTED_POLICIES[0] and (strict_failed or strict_full is None):
                    failure = _failure(condition, worker_id, StageB3RuntimeError("strict-full failed"), blocked_by=str(strict_condition["execution_key"]))
                    durability.append_jsonl_durable(failure_path, failure)
                    continue
                try:
                    started = time.perf_counter()
                    result = backend.generate(
                        artifacts["prompt"],
                        str(condition["policy_name"]),
                        **_policy_kwargs(condition, artifacts["token_ids"]),
                    )
                    record = _build_record(
                        output_root, logical, condition, result,
                        None if condition["policy_name"] == EXPECTED_POLICIES[0] else strict_full,
                        worker_id, assigned_device,
                    )
                    record["policy_total_seconds"] = time.perf_counter() - started
                    durability.append_jsonl_durable(record_path, record)
                    existing[execution_key] = record
                    completed += 1
                    if condition["policy_name"] == EXPECTED_POLICIES[0]:
                        strict_full = record
                    durability.atomic_write_json(worker_progress_path, {
                        "timestamp_utc": durability.utc_now(),
                        "status": "RUNNING",
                        "worker_id": worker_id,
                        "completed_records": completed,
                        "expected_records": expected_records,
                        "current_logical_unit_id": logical["logical_unit_id"],
                        "current_policy": condition["policy_name"],
                    })
                    event_queue.put({"type": "record_committed", "worker_id": worker_id, "execution_key": execution_key})
                except Exception as exc:
                    durability.append_jsonl_durable(failure_path, _failure(condition, worker_id, exc))
                    event_queue.put({"type": "record_failed", "worker_id": worker_id, "execution_key": execution_key, "error": str(exc)})
                    if condition["policy_name"] == EXPECTED_POLICIES[0]:
                        strict_failed = True
                    continue
                finally:
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
        failure_count = len(durability.scan_jsonl(failure_path, allow_incomplete_tail=True)[0])
        worker_status = "COMPLETED" if completed == expected_records and failure_count == 0 else "COMPLETED_WITH_FAILURES"
        durability.atomic_write_json(worker_progress_path, {
            "timestamp_utc": durability.utc_now(),
            "status": worker_status,
            "worker_id": worker_id,
            "completed_records": completed,
            "expected_records": expected_records,
            "failure_count": failure_count,
        })
        heartbeat.finish(worker_status, stage="complete", completed_records=completed, failure_count=failure_count)
        event_queue.put({"type": "worker_complete", "worker_id": worker_id, "completed_records": completed, "failure_count": failure_count})
    except Exception as exc:
        failure = {
            "timestamp_utc": durability.utc_now(),
            "status": "worker_exception",
            "worker_id": worker_id,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        durability.append_jsonl_durable(failure_path, failure)
        durability.atomic_write_json(worker_dir / "worker_exception.json", failure)
        if heartbeat is not None:
            heartbeat.finish("FAILED", stage="worker_exception", error=str(exc))
        event_queue.put({"type": "worker_failed", "worker_id": worker_id, "error": str(exc)})
        raise


def _publish_global_progress(output_root: Path, processes, *, started: float, resume_skipped: int) -> dict:
    rows = _load_existing(output_root)
    failures = _load_failures(output_root)
    keys = [str(row["execution_key"]) for row in rows]
    duplicate_count = len(keys) - len(set(keys))
    active = sum(process.is_alive() for process in processes)
    status = "RUNNING" if active else ("COMPLETED" if len(rows) == 180 and not failures and not duplicate_count else "FAILED")
    payload = {
        "timestamp_utc": durability.utc_now(),
        "status": status,
        "completed_records": len(rows),
        "expected_records": 180,
        "completed_strict_full": sum(row.get("policy_name") == EXPECTED_POLICIES[0] for row in rows),
        "completed_streamingllm": sum(row.get("policy_name") == EXPECTED_POLICIES[1] for row in rows),
        "completed_h2o": sum(row.get("policy_name") == EXPECTED_POLICIES[2] for row in rows),
        "active_workers": active,
        "failure_count": len(failures),
        "duplicate_execution_keys": duplicate_count,
        "resume_skipped_records": resume_skipped,
        "elapsed_seconds": time.perf_counter() - started,
        "full_data_model_run_started": False,
        "strict_reproduction_ready": False,
    }
    durability.atomic_write_json(output_root / "progress/global_progress.json", payload)
    durability.atomic_write_jsonl(output_root / "records/records.jsonl", sorted(rows, key=lambda row: str(row["execution_key"])))
    return payload


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.shared_prefill != "off":
        raise StageB3RuntimeError("shared GPU prefill must remain off")
    if not 10 <= args.heartbeat_seconds <= 60:
        raise StageB3RuntimeError("heartbeat interval must be between 10 and 60 seconds")
    output_root = Path(args.output_root).resolve()
    dry_run_artifact_consumer(output_root)
    seal = verify_runtime_manifest_seal(output_root)
    condition_rows = read_jsonl(output_root / "runtime_contract/runtime_condition_manifest.jsonl")
    existing = _load_existing(output_root)
    if existing and not args.resume:
        raise StageB3RuntimeError("existing records require explicit --resume")
    resume_plan = plan_resume(condition_rows, existing)
    durability.atomic_write_json(output_root / "progress/resume_plan.json", resume_plan)
    devices = _visible_devices(args.workers)
    context = mp.get_context("spawn")
    event_queue = context.Queue()
    processes = [
        context.Process(
            target=_worker_main,
            args=(worker_id, devices[worker_id], str(output_root), existing, args.heartbeat_seconds, event_queue),
            name=f"stage-b3-worker-{worker_id}",
        )
        for worker_id in range(args.workers)
    ]
    started = time.perf_counter()
    durability.atomic_write_json(output_root / "progress/execution_start.json", {
        "timestamp_utc": durability.utc_now(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "workers": 2,
        "assigned_devices": devices,
        "shared_prefill": False,
        "runtime_manifest_sha256": seal["seal_sha256"],
        "resume_skipped_records": resume_plan["completed_execution_keys"],
    })
    for process in processes:
        process.start()
    while any(process.is_alive() for process in processes):
        try:
            event_queue.get(timeout=5.0)
        except queue.Empty:
            pass
        _publish_global_progress(
            output_root, processes, started=started,
            resume_skipped=int(resume_plan["completed_execution_keys"]),
        )
    for process in processes:
        process.join()
    progress = _publish_global_progress(
        output_root, processes, started=started,
        resume_skipped=int(resume_plan["completed_execution_keys"]),
    )
    exit_codes = [process.exitcode for process in processes]
    durability.atomic_write_json(output_root / "progress/worker_exit_report.json", {
        "timestamp_utc": durability.utc_now(),
        "worker_exit_codes": exit_codes,
        "global_status": progress["status"],
        "active_workers": 0,
    })
    if progress["status"] != "COMPLETED" or any(code != 0 for code in exit_codes):
        raise StageB3RuntimeError(
            f"Stage B.3 preflight execution incomplete: status={progress['status']} exit_codes={exit_codes}"
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"STAGE_B3_RUNTIME_FAILED error_type={type(exc).__name__} error={exc}", flush=True)
        raise

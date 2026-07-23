"""Observable, crash-safe context-parallel runner for the strict-KV pilot.

This runner is intentionally an engineering layer over the locked pilot
semantics.  It keeps all seven policy runs of a context on one GPU worker and
does not share GPU prefill/KV state between strict-full, StreamingLLM, or H2O.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import socket
import sys
import time
import traceback
from typing import Mapping, Sequence

import torch

from scripts import run_strict_kv_method_specific_pilot_50sample as pilot
from scripts import strict_kv_pilot_runtime as runtime
from src.kv.h2o_prefill_core import PAPER_STYLE_FULL_PROMPT
from src.kv.strict_backend.cache_state import (
    FULL_KV_STRICT_BACKEND,
    H2O_STRICT_CANDIDATE,
    STREAMINGLLM_STRICT_CANDIDATE,
)
from src.kv.strict_backend.generation_loop import StrictQwenGenerationBackend
from src.utils.io import read_json, read_jsonl, read_yaml, write_csv, write_json, write_jsonl
from src.utils.seed import set_seed


ENGINEERING_SMOKE_TASK = "LaMP-2"
ENGINEERING_SMOKE_METHOD = "rag"
SHARED_PREFILL_OFF = "off"


class DualWorkerPilotError(RuntimeError):
    """Raised when the observable runner cannot preserve strict semantics."""


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run the observable two-GPU strict-KV pilot worker.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", required=True, choices=("smoke", "shard"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--smoke-report")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--context-orders", default="0,1")
    parser.add_argument("--frozen-smoke-reference", default=os.environ.get("STRICT_KV_SINGLE_WORKER_SMOKE_ROOT", ""))
    parser.add_argument("--heartbeat-seconds", type=float, default=30.0)
    parser.add_argument("--shared-prefill-mode", choices=(SHARED_PREFILL_OFF,), default=SHARED_PREFILL_OFF)
    return parser.parse_args(argv)


def _generation_config_hash(cfg: Mapping[str, object]) -> str:
    return pilot._sha256_value({
        "model": dict(cfg["model"]),
        "generation": dict(cfg["generation"]),
        "strict_backend": dict(cfg["strict_backend"]),
    })


def _context_result_key(context: Mapping[str, object], policy: str, budget: object, generation_hash: str) -> tuple:
    return runtime.canonical_record_key({
        "task": context["task"],
        "prompt_method": context["prompt_method"],
        "sample_key": context["sample_key"],
        "policy": policy,
        "budget": budget,
        "generation_config_hash": generation_hash,
        "prompt_sha256": context["prompt_sha256"],
    })


def _expected_keys(contexts: Sequence[Mapping[str, object]], budgets: Sequence[int], generation_hash: str) -> set[tuple]:
    output: set[tuple] = set()
    for context in contexts:
        output.add(_context_result_key(context, FULL_KV_STRICT_BACKEND, "full", generation_hash))
        for policy in (STREAMINGLLM_STRICT_CANDIDATE, H2O_STRICT_CANDIDATE):
            for budget in budgets:
                output.add(_context_result_key(context, policy, int(budget), generation_hash))
    return output


def _worker_directory(shard_output: Path, worker_id: int) -> Path:
    return shard_output / "workers" / f"worker_{worker_id}"


def _worker_record_path(shard_output: Path, worker_id: int) -> Path:
    return _worker_directory(shard_output, worker_id) / "records.jsonl"


def _worker_failure_path(shard_output: Path, worker_id: int) -> Path:
    return _worker_directory(shard_output, worker_id) / "failures.jsonl"


def _worker_heartbeat_path(shard_output: Path, worker_id: int) -> Path:
    return _worker_directory(shard_output, worker_id) / "heartbeat.json"


def _worker_timing_path(shard_output: Path, worker_id: int) -> Path:
    return _worker_directory(shard_output, worker_id) / "timing.jsonl"


def _visible_devices(worker_count: int) -> list[str]:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    devices = [item.strip() for item in raw.split(",") if item.strip()]
    if len(devices) < worker_count:
        raise DualWorkerPilotError(
            "dual-worker runner requires one distinct CUDA_VISIBLE_DEVICES entry per worker; "
            f"workers={worker_count}, visible={devices}"
        )
    selected = devices[:worker_count]
    if len(set(selected)) != worker_count:
        raise DualWorkerPilotError("worker CUDA assignments are not distinct")
    return selected


def _safe_cuda_memory() -> dict:
    if not torch.cuda.is_available():
        return {"available": False}
    try:
        return {
            "available": True,
            "current_device": int(torch.cuda.current_device()),
            "allocated_mb": round(torch.cuda.memory_allocated() / (1024 * 1024), 2),
            "reserved_mb": round(torch.cuda.memory_reserved() / (1024 * 1024), 2),
            "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2),
            "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024 * 1024), 2),
        }
    except Exception as exc:
        return {"available": True, "warning": f"{type(exc).__name__}: {exc}"}


def _live_records(paths: Sequence[Path]) -> tuple[dict[tuple, dict], list[dict], int, int]:
    """Read committed rows while workers may be appending one final line.

    Duplicate rows are retained as finalization evidence instead of raising during
    coordinator polling. This lets the coordinator write one terminal FAILED
    progress file after every worker has exited.
    """
    records: dict[tuple, dict] = {}
    partials: list[dict] = []
    duplicate_records = 0
    conflicting_duplicate_records = 0
    for path in paths:
        rows, partial = runtime.scan_jsonl(path, allow_incomplete_tail=True)
        if partial is not None:
            partials.append(partial)
        for row in rows:
            key = runtime.canonical_record_key(row)
            if key in records:
                previous = records[key]
                if runtime.canonical_json(previous) != runtime.canonical_json(row):
                    conflicting_duplicate_records += 1
                else:
                    duplicate_records += 1
                continue
            records[key] = row
    return records, partials, duplicate_records, conflicting_duplicate_records


def _read_failures(paths: Sequence[Path]) -> list[dict]:
    rows: list[dict] = []
    for path in paths:
        values, _ = runtime.scan_jsonl(path, allow_incomplete_tail=True)
        rows.extend(values)
    return rows


def _write_progress(
    shard_output: Path,
    *,
    records: Mapping[tuple, Mapping[str, object]],
    expected_records: int,
    context_count: int,
    workers: int,
    started: float,
    worker_paths: Sequence[Path],
    failures: Sequence[Mapping[str, object]],
    resume_skipped: int,
    partial_tails: Sequence[Mapping[str, object]],
    duplicate_records: int,
    conflicting_duplicate_records: int,
) -> None:
    worker_heartbeats = []
    for path in worker_paths:
        if not path.exists():
            continue
        try:
            worker_heartbeats.append(json.loads(path.read_text(encoding="utf-8")))
        except Exception as exc:
            worker_heartbeats.append({"path": str(path), "warning": f"{type(exc).__name__}: {exc}"})
    elapsed = max(0.0, time.perf_counter() - started)
    completed = len(records)
    rate = completed / elapsed * 3600.0 if elapsed > 0 else 0.0
    remaining = (expected_records - completed) / (completed / elapsed) if completed and elapsed > 0 else None
    completed_contexts = len({
        (row["task"], row["prompt_method"], row["sample_key"])
        for row in records.values()
        if row["policy"] == FULL_KV_STRICT_BACKEND
    })
    payload = {
        "timestamp_utc": runtime.utc_now(),
        "status": "RUNNING",
        "completed_contexts": completed_contexts,
        "expected_contexts": context_count,
        "completed_records": completed,
        "expected_records": expected_records,
        "active_workers": workers,
        "last_progress_timestamp": max(
            [row.get("record_committed_at_utc", "") for row in records.values()] or [None]
        ),
        "elapsed_seconds": elapsed,
        "records_per_hour": rate,
        "estimated_remaining_seconds": remaining,
        "duplicate_count": duplicate_records,
        "conflicting_duplicate_count": conflicting_duplicate_records,
        "failure_count": len(failures),
        "resume_skipped_count": resume_skipped,
        "partial_tail_observations": list(partial_tails),
        "worker_heartbeats": worker_heartbeats,
    }
    runtime.atomic_write_json(shard_output / "progress.json", payload)
    runtime.atomic_write_jsonl(
        shard_output / "records.jsonl",
        [records[key] for key in sorted(records, key=runtime.canonical_json)],
    )


def _finalize_progress(
    shard_output: Path,
    *,
    records: Mapping[tuple, Mapping[str, object]],
    expected_keys: set[tuple],
    expected_records: int,
    context_count: int,
    worker_paths: Sequence[Path],
    worker_exit_codes: Mapping[str, int | None],
    failures: Sequence[Mapping[str, object]],
    partial_tails: Sequence[Mapping[str, object]],
    resume_skipped: int,
    duplicate_records: int = 0,
    conflicting_duplicate_records: int = 0,
    failure_reason: str | None = None,
) -> dict:
    heartbeats: list[dict] = []
    for path in worker_paths:
        try:
            value = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"path": str(path), "status": "MISSING"}
        except Exception as exc:
            value = {"path": str(path), "status": "UNREADABLE", "warning": f"{type(exc).__name__}: {exc}"}
        heartbeats.append(value if isinstance(value, dict) else {"path": str(path), "status": "UNREADABLE"})

    actual_keys = set(records)
    missing_keys = expected_keys - actual_keys
    unexpected_keys = actual_keys - expected_keys
    completed_workers = sum(
        worker_exit_codes.get(str(index)) == 0
        and str(heartbeats[index].get("status")) == "COMPLETED"
        for index in range(len(worker_paths))
    )
    failed_workers = len(worker_paths) - completed_workers
    heartbeats_complete = len(heartbeats) == len(worker_paths) and all(str(row.get("status")) == "COMPLETED" for row in heartbeats)
    exit_codes_complete = len(worker_exit_codes) == len(worker_paths) and all(code == 0 for code in worker_exit_codes.values())
    failure_details = {
        "missing_records": len(missing_keys),
        "unexpected_records": len(unexpected_keys),
        "duplicate_records": duplicate_records,
        "conflicting_duplicate_records": conflicting_duplicate_records,
        "partial_tail_records": len(partial_tails),
        "failure_count": len(failures),
    }
    validation_ok = exit_codes_complete and heartbeats_complete and all(value == 0 for value in failure_details.values()) and not failure_reason

    reason_parts = [
        f"{name}={value}"
        for name, value in failure_details.items()
        if value
    ]
    if not heartbeats_complete:
        reason_parts.append("worker_heartbeat_not_completed")
    if not exit_codes_complete:
        reason_parts.append("worker_exit_code_nonzero")
    if failure_reason:
        reason_parts.append(str(failure_reason))
    now = runtime.utc_now()
    completed_contexts = len({
        (row.get("task"), row.get("prompt_method"), row.get("sample_key"))
        for row in records.values()
        if row.get("policy") == FULL_KV_STRICT_BACKEND
    })
    payload = {
        "timestamp_utc": now,
        "status": "COMPLETED" if validation_ok else "FAILED",
        "active_workers": 0,
        "completed_workers": completed_workers,
        "failed_workers": failed_workers,
        "completed_contexts": completed_contexts,
        "expected_contexts": context_count,
        "completed_records": len(records),
        "expected_records": expected_records,
        **failure_details,
        "duplicate_count": duplicate_records,
        "failure_reason": None if validation_ok else "; ".join(reason_parts),
        "resume_skipped_count": resume_skipped,
        "last_progress_timestamp": now,
        "completion_timestamp": now,
        "worker_heartbeats": heartbeats,
    }
    runtime.atomic_write_jsonl(
        shard_output / "records.jsonl",
        [records[key] for key in sorted(records, key=runtime.canonical_json)],
    )

    runtime.atomic_write_json(shard_output / "progress.json", payload)
    return payload


def _require_completed_finalization(progress: Mapping[str, object]) -> None:
    if progress.get("status") != "COMPLETED":
        raise DualWorkerPilotError(f"coordinator finalization failed: {progress.get('failure_reason')}")

def _timing_record(
    context: Mapping[str, object],
    result,
    *,
    policy: str,
    budget: object,
    policy_total_seconds: float,
    record_build_seconds: float,
    worker_id: int,
    device: str,
) -> dict:
    runtime_stats = dict(result.runtime_stats or {})
    strict_timing = dict(runtime_stats.get("timing") or {})
    prefill = dict((result.cache_snapshot.get("h2o_prefill") or {}).get("timing") or {})
    initial_selection = prefill.get("initial_cache_selection_seconds")
    decode_selection_cpu = prefill.get("decode_selection_cpu_seconds")
    return {
        "context_prepare_seconds": float(context.get("context_prepare_seconds", 0.0)),
        "prompt_build_seconds": float(context.get("prompt_build_seconds", 0.0)),
        "tokenization_seconds": strict_timing.get("tokenization_seconds"),
        "prefill_seconds": strict_timing.get("prefill_seconds"),
        "prefill_score_seconds": strict_timing.get("prefill_score_seconds"),
        "cache_selection_seconds": initial_selection,
        "decode_selection_cpu_seconds": decode_selection_cpu,
        "decode_seconds": strict_timing.get("decode_seconds"),
        "parse_and_record_seconds": record_build_seconds,
        "policy_total_seconds": policy_total_seconds,
        "serialization_seconds": None,
        "fsync_seconds": None,
        "prompt_tokens": runtime_stats.get("prompt_tokens"),
        "generated_tokens": runtime_stats.get("generated_tokens"),
        "prefill_tokens_per_second": (
            float(runtime_stats.get("prompt_tokens")) / float(strict_timing["prefill_seconds"])
            if strict_timing.get("prefill_seconds") not in (None, 0) else None
        ),
        "decode_tokens_per_second": (
            float(runtime_stats.get("generated_tokens")) / float(strict_timing["decode_seconds"])
            if strict_timing.get("decode_seconds") not in (None, 0) else None
        ),
        "total_tokens_per_second": runtime_stats.get("tokens_per_second"),
        "decode_steps": len(result.generation_steps),
        "eviction_count": int(result.cache_snapshot.get("eviction_count", 0)),
        "peak_cuda_allocated_mb": runtime_stats.get("peak_cuda_allocated_mb"),
        "peak_cuda_reserved_mb": runtime_stats.get("peak_cuda_reserved_mb"),
        "worker_id": worker_id,
        "assigned_cuda_device": device,
        "task": context["task"],
        "prompt_method": context["prompt_method"],
        "sample_key": context["sample_key"],
        "policy": policy,
        "budget": budget,
    }


def _commit_record(
    *,
    record: dict,
    timing: dict,
    records_path: Path,
    timings_path: Path,
    heartbeat: runtime.HeartbeatWriter,
    completed_records: int,
    expected_records: int,
) -> tuple[int, dict]:
    heartbeat.update(status="WRITING", current_stage="record_commit")
    record["record_committed_at_utc"] = runtime.utc_now()
    timing_info = runtime.append_jsonl_durable(records_path, record)
    timing.update(timing_info)
    timing["record_key"] = runtime.canonical_key_text(record)
    timing["record_committed_at_utc"] = record["record_committed_at_utc"]
    runtime.append_jsonl_durable(timings_path, timing)
    completed_records += 1
    elapsed = max(1e-9, time.perf_counter() - float(heartbeat.snapshot().get("worker_started_monotonic", time.perf_counter())))
    heartbeat.update(
        status="RUNNING",
        current_stage="idle",
        completed_records=completed_records,
        expected_records=expected_records,
        last_completed_record_key=timing["record_key"],
        elapsed_seconds=elapsed,
        records_per_hour=completed_records / elapsed * 3600.0,
        estimated_remaining_seconds=(expected_records - completed_records) / (completed_records / elapsed) if completed_records else None,
    )
    return completed_records, timing_info


def _policy_kwargs(policy: str, budget: int, sink_size: int, context: Mapping[str, object]) -> dict:
    kwargs = {"kv_budget": budget, "expected_prompt_token_ids": context["prompt_token_ids"]}
    if policy == STREAMINGLLM_STRICT_CANDIDATE:
        kwargs["sink_size"] = sink_size
    elif policy == H2O_STRICT_CANDIDATE:
        kwargs.update({
            "heavy_budget": budget // 2,
            "recent_budget": budget // 2,
            "h2o_prefill_mode": PAPER_STYLE_FULL_PROMPT,
            "record_retained_positions": True,
        })
    return kwargs


def _failure_row(context: Mapping[str, object], policy: str, budget: object, exc: Exception, worker_id: int) -> dict:
    return {
        "timestamp_utc": runtime.utc_now(),
        "task": context["task"],
        "prompt_method": context["prompt_method"],
        "sample_key": context["sample_key"],
        "policy": policy,
        "budget": budget,
        "worker_id": worker_id,
        "status": "infrastructure_exception",
        "error_type": type(exc).__name__,
        "error": str(exc),
        "traceback": traceback.format_exc(),
    }


def _worker_main(
    worker_id: int,
    assigned_device: str,
    cfg: dict,
    contexts: list[dict],
    shard_id: int | str,
    manifest_hash: str,
    shard_output_text: str,
    existing_records: dict,
    heartbeat_seconds: float,
    event_queue,
) -> None:
    # The spawned worker sets a one-device visibility mask before model load.
    os.environ["CUDA_VISIBLE_DEVICES"] = assigned_device
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    set_seed(int(cfg["seed"]))
    shard_output = Path(shard_output_text)
    worker_dir = _worker_directory(shard_output, worker_id)
    worker_dir.mkdir(parents=True, exist_ok=True)
    records_path = _worker_record_path(shard_output, worker_id)
    failures_path = _worker_failure_path(shard_output, worker_id)
    timings_path = _worker_timing_path(shard_output, worker_id)
    generation_hash = _generation_config_hash(cfg)
    expected_records = len(contexts) * pilot.RUNS_PER_CONTEXT
    worker_started = time.perf_counter()
    heartbeat = runtime.HeartbeatWriter(
        _worker_heartbeat_path(shard_output, worker_id),
        {
            "status": "STARTING",
            "parent_slurm_job_id": os.environ.get("SLURM_ARRAY_JOB_ID", os.environ.get("SLURM_JOB_ID")),
            "array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
            "worker_id": worker_id,
            "assigned_cuda_device": assigned_device,
            "task": contexts[0]["task"] if contexts else None,
            "method": contexts[0]["prompt_method"] if contexts else None,
            "completed_records": 0,
            "expected_records": expected_records,
            "worker_started_monotonic": worker_started,
            "shared_prefill_mode": SHARED_PREFILL_OFF,
        },
        interval_seconds=heartbeat_seconds,
        memory_provider=_safe_cuda_memory,
    )
    heartbeat.start()
    try:
        existing_for_worker = {
            key: row for key, row in existing_records.items()
            if int(row.get("worker_id", worker_id)) == worker_id
        }
        completed_records = len(existing_for_worker)
        model_started = time.perf_counter()
        heartbeat.update(status="RUNNING", current_stage="model_load")
        model, tokenizer = pilot._load_strict_model(cfg)
        model_load_seconds = time.perf_counter() - model_started
        backend = StrictQwenGenerationBackend(
            model,
            tokenizer,
            max_new_tokens=int(cfg["generation"]["max_new_tokens"]),
            top_k=int(cfg["generation"]["top_k_logits"]),
        )
        runtime.atomic_write_json(worker_dir / "worker_runtime.json", {
            "worker_id": worker_id,
            "assigned_cuda_device": assigned_device,
            "hostname": socket.gethostname(),
            "pid": os.getpid(),
            "model_load_seconds": model_load_seconds,
            "shared_prefill_mode": SHARED_PREFILL_OFF,
            "context_count": len(contexts),
        })
        budgets = list(map(int, cfg["budget_grid"]))
        sink_size = int(cfg["strict_backend"]["sink_size"])
        config_hash = pilot._sha256_value(cfg)
        for local_index, context in enumerate(contexts):
            heartbeat.update(
                status="RUNNING",
                current_stage="context_prepare",
                current_sample_index=int(context["selection_order"]),
                current_sample_id=str(context["sample"].get("id", context["sample"].get("sample_id", ""))),
                current_policy=None,
                current_budget=None,
            )
            full_key = _context_result_key(context, FULL_KV_STRICT_BACKEND, "full", generation_hash)
            strict_full = existing_records.get(full_key)
            if strict_full is None:
                try:
                    heartbeat.update(current_stage="strict_full", current_policy=FULL_KV_STRICT_BACKEND, current_budget="full")
                    policy_started = time.perf_counter()
                    result = backend.generate(
                        context["raw_prompt"],
                        FULL_KV_STRICT_BACKEND,
                        kv_budget=max(budgets),
                        expected_prompt_token_ids=context["prompt_token_ids"],
                    )
                    policy_total_seconds = time.perf_counter() - policy_started
                    record_started = time.perf_counter()
                    strict_full = pilot._record(
                        shard_output, context, result, FULL_KV_STRICT_BACKEND, None, None,
                        cfg, config_hash, manifest_hash, shard_id,
                    )
                    record_build_seconds = time.perf_counter() - record_started
                    strict_full.update({
                        "generation_config_hash": generation_hash,
                        "worker_id": worker_id,
                        "assigned_cuda_device": assigned_device,
                        "shared_prefill_mode": SHARED_PREFILL_OFF,
                        "completion_status": "completed_success",
                    })
                    timing = _timing_record(
                        context, result, policy=FULL_KV_STRICT_BACKEND, budget="full",
                        policy_total_seconds=policy_total_seconds,
                        record_build_seconds=record_build_seconds,
                        worker_id=worker_id, device=assigned_device,
                    )
                    completed_records, _ = _commit_record(
                        record=strict_full, timing=timing, records_path=records_path,
                        timings_path=timings_path, heartbeat=heartbeat,
                        completed_records=completed_records, expected_records=expected_records,
                    )
                    existing_records[full_key] = strict_full
                except Exception as exc:
                    failure = _failure_row(context, FULL_KV_STRICT_BACKEND, "full", exc, worker_id)
                    runtime.append_jsonl_durable(failures_path, failure)
                    for policy in (STREAMINGLLM_STRICT_CANDIDATE, H2O_STRICT_CANDIDATE):
                        for budget in budgets:
                            runtime.append_jsonl_durable(failures_path, {
                                **failure, "policy": policy, "budget": budget,
                                "blocked_by": FULL_KV_STRICT_BACKEND,
                            })
                    pilot._release_cuda()
                    continue
            for policy in (STREAMINGLLM_STRICT_CANDIDATE, H2O_STRICT_CANDIDATE):
                for budget in budgets:
                    key = _context_result_key(context, policy, budget, generation_hash)
                    if key in existing_records:
                        continue
                    try:
                        heartbeat.update(current_stage="policy_generation", current_policy=policy, current_budget=budget)
                        policy_started = time.perf_counter()
                        result = backend.generate(context["raw_prompt"], policy, **_policy_kwargs(policy, budget, sink_size, context))
                        policy_total_seconds = time.perf_counter() - policy_started
                        record_started = time.perf_counter()
                        record = pilot._record(
                            shard_output, context, result, policy, budget, strict_full,
                            cfg, config_hash, manifest_hash, shard_id,
                        )
                        record_build_seconds = time.perf_counter() - record_started
                        record.update({
                            "generation_config_hash": generation_hash,
                            "worker_id": worker_id,
                            "assigned_cuda_device": assigned_device,
                            "shared_prefill_mode": SHARED_PREFILL_OFF,
                            "completion_status": "completed_success",
                        })
                        timing = _timing_record(
                            context, result, policy=policy, budget=budget,
                            policy_total_seconds=policy_total_seconds,
                            record_build_seconds=record_build_seconds,
                            worker_id=worker_id, device=assigned_device,
                        )
                        completed_records, _ = _commit_record(
                            record=record, timing=timing, records_path=records_path,
                            timings_path=timings_path, heartbeat=heartbeat,
                            completed_records=completed_records, expected_records=expected_records,
                        )
                        existing_records[key] = record
                    except Exception as exc:
                        runtime.append_jsonl_durable(failures_path, _failure_row(context, policy, budget, exc, worker_id))
                    finally:
                        pilot._release_cuda()
            event_queue.put({"type": "context_complete", "worker_id": worker_id, "selection_order": context["selection_order"], "local_index": local_index})
        heartbeat.finish("COMPLETED", current_stage="complete", completed_records=completed_records)
        event_queue.put({"type": "worker_complete", "worker_id": worker_id, "completed_records": completed_records})
    except Exception as exc:
        failure = {
            "timestamp_utc": runtime.utc_now(), "worker_id": worker_id,
            "status": "worker_exception", "error_type": type(exc).__name__,
            "error": str(exc), "traceback": traceback.format_exc(),
        }
        runtime.append_jsonl_durable(failures_path, failure)
        runtime.atomic_write_json(worker_dir / "worker_exception.json", failure)
        heartbeat.finish("FAILED", current_stage="worker_exception", error=failure["error"])
        event_queue.put({"type": "worker_failed", "worker_id": worker_id, "error": failure["error"]})
        raise


def _run_workers(
    cfg: dict,
    *,
    shard_output: Path,
    contexts: Sequence[dict],
    shard_id: int | str,
    manifest_hash: str,
    workers: int,
    resume: bool,
    heartbeat_seconds: float,
) -> tuple[list[dict], list[dict], dict]:
    if workers not in (1, 2):
        raise DualWorkerPilotError("observable pilot runner supports exactly one or two context workers")
    assignments = runtime.partition_contexts(contexts, workers)
    devices = _visible_devices(workers)
    shard_output.mkdir(parents=True, exist_ok=True)
    record_paths = [_worker_record_path(shard_output, worker_id) for worker_id in range(workers)]
    failure_paths = [_worker_failure_path(shard_output, worker_id) for worker_id in range(workers)]
    heartbeat_paths = [_worker_heartbeat_path(shard_output, worker_id) for worker_id in range(workers)]
    if not resume and any(path.exists() and path.stat().st_size for path in record_paths + failure_paths):
        raise DualWorkerPilotError("existing worker records require explicit --resume")
    recovery_dir = shard_output / "recovery" if resume else None
    existing_records, recoveries = runtime.load_unique_records(record_paths, recovery_dir=recovery_dir)
    generation_hash = _generation_config_hash(cfg)
    expected = _expected_keys(contexts, list(map(int, cfg["budget_grid"])), generation_hash)
    unknown = set(existing_records) - expected
    if unknown:
        raise DualWorkerPilotError(f"resume records are outside the frozen expected plan: {len(unknown)}")
    resume_skipped = len(existing_records)
    context_owner = {
        (str(row["task"]), str(row["prompt_method"]), str(row["sample_key"])): worker_id
        for worker_id, assigned in enumerate(assignments)
        for row in assigned
    }
    for row in existing_records.values():
        owner = context_owner.get((str(row["task"]), str(row["prompt_method"]), str(row["sample_key"])))
        if owner is None or int(row.get("worker_id", -1)) != owner:
            raise DualWorkerPilotError("resume record worker ownership differs from deterministic context assignment")
    runtime.atomic_write_json(shard_output / "resume_report.json", {
        "resume_requested": bool(resume),
        "source_of_truth": "validated_canonical_worker_records",
        "completed_records_loaded": resume_skipped,
        "expected_records": len(expected),
        "missing_records_at_start": len(expected - set(existing_records)),
        "tail_recoveries": recoveries,
        "strict_full_repeat_prevented": True,
    })
    context = mp.get_context("spawn")
    events = context.Queue()
    processes = []
    for worker_id, assigned in enumerate(assignments):
        process = context.Process(
            target=_worker_main,
            args=(
                worker_id, devices[worker_id], cfg, assigned, shard_id, manifest_hash,
                str(shard_output.resolve()), existing_records, heartbeat_seconds, events,
            ),
            name=f"strict-kv-worker-{worker_id}",
        )
        process.start()
        processes.append(process)
    started = time.perf_counter()
    events_seen: list[dict] = []
    while any(process.is_alive() for process in processes):
        try:
            while True:
                events_seen.append(events.get_nowait())
        except queue.Empty:
            pass
        records, partials, duplicate_records, conflicting_duplicate_records = _live_records(record_paths)
        failures = _read_failures(failure_paths)
        _write_progress(
            shard_output, records=records, expected_records=len(expected), context_count=len(contexts),
            workers=workers, started=started, worker_paths=heartbeat_paths, failures=failures,
            resume_skipped=resume_skipped, partial_tails=partials,
            duplicate_records=duplicate_records,
            conflicting_duplicate_records=conflicting_duplicate_records,
        )
        time.sleep(5)
    for process in processes:
        process.join()
    try:
        while True:
            events_seen.append(events.get_nowait())
    except queue.Empty:
        pass
    records, partials, duplicate_records, conflicting_duplicate_records = _live_records(record_paths)
    failures = _read_failures(failure_paths)
    exit_codes = {str(worker_id): process.exitcode for worker_id, process in enumerate(processes)}
    final_progress = _finalize_progress(
        shard_output, records=records, expected_keys=expected, expected_records=len(expected),
        context_count=len(contexts), worker_paths=heartbeat_paths, worker_exit_codes=exit_codes,
        failures=failures, partial_tails=partials, resume_skipped=resume_skipped,
        duplicate_records=duplicate_records,
        conflicting_duplicate_records=conflicting_duplicate_records,
    )
    status = "PASS" if final_progress["status"] == "COMPLETED" else "FAIL"
    runtime.atomic_write_json(shard_output / "worker_coordinator_report.json", {
        "status": status,
        "workers": workers,
        "assigned_cuda_devices": devices,
        "context_assignment": {
            str(worker_id): [int(row["selection_order"]) for row in assigned]
            for worker_id, assigned in enumerate(assignments)
        },
        "worker_exit_codes": exit_codes,
        "event_count": len(events_seen),
        "total_shard_seconds": max(0.0, time.perf_counter() - started),
        "completed_records": len(records),
        "expected_records": len(expected),
        "failure_count": final_progress["failure_count"],
        "final_progress_status": final_progress["status"],
        "completed_workers": final_progress["completed_workers"],
        "failed_workers": final_progress["failed_workers"],
        "missing_records": final_progress["missing_records"],
        "unexpected_records": final_progress["unexpected_records"],
        "duplicate_count": final_progress["duplicate_records"],
        "conflicting_duplicate_records": final_progress["conflicting_duplicate_records"],
        "partial_tail_records": final_progress["partial_tail_records"],
        "partial_tail_observations": partials,
        "failure_reason": final_progress["failure_reason"],
        "shared_prefill_mode": SHARED_PREFILL_OFF,
    })
    _require_completed_finalization(final_progress)
    return [records[key] for key in sorted(records, key=runtime.canonical_json)], failures, {
        "workers": workers,
        "devices": devices,
        "resume_skipped": resume_skipped,
        "recoveries": recoveries,
        "record_paths": [str(path.resolve()) for path in record_paths],
    }


def _shared_prefill_audit(output_dir: Path) -> dict:
    audit = {
        "shared_prefill_mode": SHARED_PREFILL_OFF,
        "default": SHARED_PREFILL_OFF,
        "verdict": "NOT_IMPLEMENTED_BY_DESIGN",
        "safe_cpu_side_reuse": [
            "frozen prompt text", "prompt hash", "prompt token IDs", "attention metadata",
            "task/parser metadata", "frozen retrieval and profile cache results",
        ],
        "already_permitted_reference_reuse": "strict-full is run exactly once per context and used only as the compression reference.",
        "gpu_prefill_verdict": "UNRESOLVED_NOT_SHARED",
        "blocking_reasons": [
            "strict-full retains the complete cache while StreamingLLM has sink/recent position semantics",
            "H2O requires paper-style full-prompt score accumulation and budget-specific heavy/recent selection",
            "cropping strict-full past_key_values is not proven equivalent to either compressed policy",
            "policy caches may be mutated during decoding and cannot be shared across policies",
            "resume cannot depend on ephemeral GPU cache state",
        ],
        "required_before_any_future_shared_mode": [
            "token IDs, logits, predictions, parser, and metrics exact",
            "H2O score and keep-index exact",
            "StreamingLLM retained positions exact",
            "per-budget cache and eviction counts exact",
            "no-compression identity exact",
        ],
        "conclusion": "Two independent GPU workers are the only active acceleration. No GPU prefill/KV/logit state is shared.",
    }
    runtime.atomic_write_json(output_dir / "shared_prefill_audit.json", audit)
    return audit


def _prepare_runtime_with_timing(cfg: dict) -> tuple[dict, list[dict], dict]:
    preparation_started = time.perf_counter()
    manifest_started = time.perf_counter()
    reference = pilot._load_reference(cfg)
    manifest, selected = pilot._load_manifest_samples(cfg, reference)
    manifest_load_seconds = time.perf_counter() - manifest_started
    tokenizer_started = time.perf_counter()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["path"], local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer_load_seconds = time.perf_counter() - tokenizer_started
    context_started = time.perf_counter()
    contexts, _, failures = pilot._build_contexts(cfg, reference, selected, tokenizer)
    if failures:
        raise DualWorkerPilotError("prompt reconstruction failed: " + failures[0])
    context_build_seconds = time.perf_counter() - context_started
    return manifest, contexts, {
        "manifest_load_seconds": manifest_load_seconds,
        "tokenizer_load_seconds": tokenizer_load_seconds,
        "profile_cache_and_context_build_seconds": context_build_seconds,
        "runtime_prepare_seconds": time.perf_counter() - preparation_started,
    }


def _scope_smoke(contexts: Sequence[dict], orders: Sequence[int]) -> list[dict]:
    scope = [
        context for context in contexts
        if context["task"] == ENGINEERING_SMOKE_TASK
        and context["prompt_method"] == ENGINEERING_SMOKE_METHOD
        and int(context["selection_order"]) in set(orders)
    ]
    if len(scope) != len(orders):
        raise DualWorkerPilotError("engineering smoke scope did not resolve each requested frozen context")
    return sorted(scope, key=lambda row: int(row["selection_order"]))


def _legacy_single_worker_regression(records: Sequence[Mapping[str, object]], reference_root: str) -> dict:
    if not reference_root:
        raise DualWorkerPilotError("set --frozen-smoke-reference or STRICT_KV_SINGLE_WORKER_SMOKE_ROOT")
    reference_path = Path(reference_root) / "per_sample" / "smoke.jsonl"
    if not reference_path.is_file():
        raise DualWorkerPilotError(f"frozen single-worker smoke records are missing: {reference_path}")
    fields = ("prompt_sha256", "prompt_token_sha256", "generated_token_ids", "parsed_prediction")
    def key(row):
        return (row["task"], row["prompt_method"], row["sample_key"], row["policy"], row["budget"])
    reference = {key(row): row for row in read_jsonl(str(reference_path))}
    candidates = {key(row): row for row in records if int(row["selection_order"]) in {0, 1}}
    if len(reference) != 14 or len(candidates) != 14 or set(reference) != set(candidates):
        return {"status": "FAIL", "reference_record_count": len(reference), "candidate_record_count": len(candidates), "mismatches": ["canonical_key_set"]}
    mismatches = []
    for record_key in sorted(reference):
        for field in fields:
            if reference[record_key].get(field) != candidates[record_key].get(field):
                mismatches.append({"key": list(record_key), "field": field})
    return {"status": "PASS" if not mismatches else "FAIL", "reference_record_count": len(reference), "candidate_record_count": len(candidates), "mismatches": mismatches}


def stage_smoke(args, cfg: dict, output_dir: Path) -> int:
    if args.workers != 2:
        raise DualWorkerPilotError("dual-GPU engineering smoke requires exactly two workers")
    report, _ = pilot._preflight(cfg, output_dir)
    if report["status"] != "PILOT_PREFLIGHT_PASS":
        raise DualWorkerPilotError("engineering smoke blocked by frozen pilot preflight")
    manifest, contexts, preparation_timing = _prepare_runtime_with_timing(cfg)
    runtime.atomic_write_json(output_dir / "runtime_preparation_timing.json", preparation_timing)
    orders = [int(value) for value in args.context_orders.split(",") if value.strip()]
    if orders != [0, 1, 2, 3]:
        raise DualWorkerPilotError("engineering smoke must use exactly frozen LaMP-2/rag context orders 0,1,2,3")
    scope = _scope_smoke(contexts, orders)
    if len(scope) * pilot.RUNS_PER_CONTEXT != 28:
        raise DualWorkerPilotError("engineering smoke must plan exactly 28 runs")
    pilot._write_common(output_dir, cfg, manifest)
    smoke_output = output_dir / "smoke_shard"
    audit = _shared_prefill_audit(output_dir)
    records, failures, worker_report = _run_workers(
        cfg, shard_output=smoke_output, contexts=scope, shard_id="dual_gpu_smoke",
        manifest_hash=manifest["manifest_sha256"], workers=args.workers, resume=args.resume,
        heartbeat_seconds=args.heartbeat_seconds,
    )
    budgets = list(map(int, cfg["budget_grid"]))
    aggregate = pilot._aggregate(records, scope, failures, budgets)
    check = pilot._check(records, failures, scope, aggregate, manifest["manifest_sha256"], budgets)
    legacy_regression = _legacy_single_worker_regression(records, args.frozen_smoke_reference)
    smoke_status = "SMOKE_PASS" if check["status"] == "PASS" and len(records) == 28 and legacy_regression["status"] == "PASS" else "SMOKE_FAILED"
    write_jsonl(str(output_dir / "per_sample" / "dual_gpu_smoke.jsonl"), records)
    write_jsonl(str(output_dir / "failures.jsonl"), failures)
    write_json(str(output_dir / "aggregate_results.json"), aggregate)
    write_csv(str(output_dir / "aggregate_results.csv"), aggregate, list(aggregate[0]) if aggregate else ["task"])
    write_json(str(output_dir / "smoke_report.json"), {
        "status": smoke_status,
        "engineering_smoke": True,
        "check": check,
        "record_count": len(records),
        "expected_model_runs": 28,
        "manifest_hash": manifest["manifest_sha256"],
        "workers": worker_report,
        "frozen_single_worker_regression": legacy_regression,
        "shared_prefill": audit,
        "h2o_prefill_mode": PAPER_STYLE_FULL_PROMPT,
        "failures": failures,
    })
    write_json(str(output_dir / "readiness.json"), {
        "state": "DUAL_GPU_ENGINEERING_SMOKE_PASS" if smoke_status == "SMOKE_PASS" else "DUAL_GPU_ENGINEERING_SMOKE_FAILED",
        "status": smoke_status,
        "formal_strict_names_unlocked": False,
        "strict_reproduction_ready": False,
        "shared_prefill_mode": SHARED_PREFILL_OFF,
    })
    print(f"status={smoke_status} records={len(records)} output_dir={output_dir}")
    return 0 if smoke_status == "SMOKE_PASS" else 1


def stage_shard(args, cfg: dict, output_dir: Path) -> int:
    if args.shard_index is None or not args.smoke_report:
        raise DualWorkerPilotError("shard stage requires --shard-index and --smoke-report")
    smoke = read_json(args.smoke_report)
    if smoke.get("status") != "SMOKE_PASS":
        raise DualWorkerPilotError("formal observable shard requires a passing engineering smoke")
    manifest, contexts, preparation_timing = _prepare_runtime_with_timing(cfg)
    runtime.atomic_write_json(output_dir / "runtime_preparation_timing.json", preparation_timing)
    pilot._require_passing_preflight(output_dir, cfg, manifest)
    if smoke.get("manifest_hash") != manifest["manifest_sha256"]:
        raise DualWorkerPilotError("engineering smoke manifest differs from formal pilot manifest")
    scope, shard_manifest = pilot._scope_shard(cfg, contexts, args.shard_index)
    pilot._write_common(output_dir, cfg, manifest)
    shard_output = pilot._shard_artifact_dir(output_dir, shard_manifest)
    shard_output.mkdir(parents=True, exist_ok=True)
    write_json(str(output_dir / "shard_manifests" / f"shard_{args.shard_index}.json"), shard_manifest)
    write_json(str(shard_output / "sample_manifest.json"), {**shard_manifest, "manifest_hash": manifest["manifest_sha256"]})
    _shared_prefill_audit(shard_output)
    records, failures, worker_report = _run_workers(
        cfg, shard_output=shard_output, contexts=scope, shard_id=args.shard_index,
        manifest_hash=manifest["manifest_sha256"], workers=args.workers, resume=args.resume,
        heartbeat_seconds=args.heartbeat_seconds,
    )
    budgets = list(map(int, cfg["budget_grid"]))
    aggregate = pilot._aggregate(records, scope, failures, budgets)
    check = pilot._check(records, failures, scope, aggregate, manifest["manifest_sha256"], budgets)
    status = "PASS" if check["status"] == "PASS" and len(records) == shard_manifest["planned_runs"] else "FAIL"
    write_json(str(shard_output / "aggregate_results.json"), aggregate)
    write_jsonl(str(output_dir / "per_sample" / f"shard_{args.shard_index}.jsonl"), records)
    write_jsonl(str(output_dir / "shard_status" / f"shard_{args.shard_index}.failures.jsonl"), failures)
    write_jsonl(str(shard_output / "failures.jsonl"), failures)
    write_json(str(output_dir / "shard_status" / f"shard_{args.shard_index}.json"), {
        "status": status, **shard_manifest, "record_count": len(records),
        "failure_count": len(failures), "aggregate_cell_count": len(aggregate),
        "shard_check": check, "worker_report": worker_report,
        "resume_status": "SUPPORTED", "shared_prefill_mode": SHARED_PREFILL_OFF,
        "h2o_prefill_mode": PAPER_STYLE_FULL_PROMPT,
        "formal_strict_names_unlocked": False, "strict_reproduction_ready": False,
    })
    write_json(str(shard_output / "shard_report.json"), {
        "status": status, **shard_manifest, "record_count": len(records),
        "failure_count": len(failures), "aggregate_cell_count": len(aggregate),
        "shard_check": check, "worker_report": worker_report,
        "resume_status": "SUPPORTED", "shared_prefill_mode": SHARED_PREFILL_OFF,
        "h2o_prefill_mode": PAPER_STYLE_FULL_PROMPT,
        "formal_strict_names_unlocked": False, "strict_reproduction_ready": False,
    })
    print(f"status={status} shard={args.shard_index} records={len(records)} output_dir={output_dir}")
    return 0 if status == "PASS" else 1


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.shared_prefill_mode != SHARED_PREFILL_OFF:
        raise DualWorkerPilotError("GPU shared prefill is unvalidated and must remain off")
    if args.heartbeat_seconds < 30.0 or args.heartbeat_seconds > 60.0:
        raise DualWorkerPilotError("heartbeat interval must be between 30 and 60 seconds")
    cfg = read_yaml(args.config)
    failures = pilot._validate_config(cfg)
    if failures:
        raise DualWorkerPilotError("frozen pilot config rejected: " + failures[0])
    set_seed(int(cfg["seed"]))
    output_dir = Path(args.output_dir).resolve()
    if args.stage == "smoke":
        return stage_smoke(args, cfg, output_dir)
    return stage_shard(args, cfg, output_dir)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"status=DUAL_GPU_ENGINEERING_SMOKE_FAILED error_type={type(exc).__name__} error={exc}", file=sys.stderr)
        raise

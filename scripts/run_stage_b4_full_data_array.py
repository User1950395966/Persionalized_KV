#!/usr/bin/env python3
"""Run one sealed Stage B.4 full-data shard with two durable GPU workers."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import time

from scripts import run_stage_b3_strict_kv_preflight as b3
from scripts import strict_kv_pilot_runtime as durability
from src.stage_b4.global_stop import GlobalStopActive, check_global_stop, write_global_stop
from src.stage_b4.prelaunch import verify_submission_seal
from src.stage_b4.runtime_contract import (
    EXPECTED_POLICIES,
    dry_run_artifact_consumer,
    plan_resume,
    read_json,
    read_jsonl,
    verify_runtime_manifest_seal,
)


_B3_VALIDATE_RESULT = b3._validate_result
_B3_PARSE_AND_METRIC = b3._parse_and_metric


class StageB4RuntimeError(RuntimeError):
    """Raised when a full-data shard cannot preserve the sealed contract."""


def _validate_runtime_result(policy: str, result) -> None:
    _B3_VALIDATE_RESULT(policy, result)
    if policy == EXPECTED_POLICIES[2]:
        checks = dict(result.policy_checks)
        compressed = checks.get("compression_triggered")
        eviction_count = checks.get("eviction_count")
        if (
            type(compressed) is not bool
            or type(eviction_count) is not int
            or eviction_count < 0
            or compressed != (eviction_count > 0)
        ):
            raise StageB4RuntimeError(
                f"H2O compression telemetry schema violation: compression_triggered={compressed!r} eviction_count={eviction_count!r}"
            )


def _parse_runtime_prediction(logical, raw: str) -> dict:
    parsed = _B3_PARSE_AND_METRIC(logical, raw)
    if parsed.get("parser_execution_status") != "PASS":
        raise StageB4RuntimeError(f"parser execution error: {parsed.get('parser_error')}")
    return parsed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--array-index", type=int, required=True)
    parser.add_argument("--workers", type=int, choices=(2,), default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--heartbeat-seconds", type=float, default=30.0)
    parser.add_argument("--shared-prefill", choices=("off",), default="off")
    return parser.parse_args(argv)


def _shard_root(output_root: Path, array_index: int) -> tuple[int, Path]:
    mapping = read_json(output_root / "submission/array_index_to_shard_id.json")
    values = mapping.get("mapping", {})
    shard_id = values.get(str(array_index))
    if type(shard_id) is not int:
        raise StageB4RuntimeError(f"array index has no sealed shard mapping: {array_index}")
    root = output_root / "shards" / f"shard_{shard_id:03d}"
    if not root.is_dir():
        raise StageB4RuntimeError(f"sealed shard root is missing: {root}")
    return shard_id, root


def _worker_entry(
    worker_id: int,
    assigned_device: str,
    shard_root_text: str,
    full_root_text: str,
    existing_rows,
    heartbeat_seconds: float,
    event_queue,
) -> None:
    full_root = Path(full_root_text)
    stop_path = full_root / "control/GLOBAL_STOP.json"
    check_global_stop(stop_path, checkpoint=f"worker_{worker_id}_before_worker_start")
    original_loader = b3.load_logical_artifact

    def guarded_loader(row, *, verify_hashes=True):
        check_global_stop(
            stop_path,
            checkpoint=f"worker_{worker_id}_before_logical_unit_loop_iteration:{row.get('logical_unit_id')}",
        )
        return original_loader(row, verify_hashes=verify_hashes)

    b3.load_logical_artifact = guarded_loader
    b3._validate_result = _validate_runtime_result
    b3._parse_and_metric = _parse_runtime_prediction
    b3._worker_main(
        worker_id,
        assigned_device,
        shard_root_text,
        existing_rows,
        heartbeat_seconds,
        event_queue,
    )


def _publish_progress(shard_root: Path, processes, *, expected_records: int, started: float, resume_skipped: int) -> dict:
    rows = b3._load_existing(shard_root)
    failures = b3._load_failures(shard_root)
    keys = [str(row["execution_key"]) for row in rows]
    duplicate_count = len(keys) - len(set(keys))
    active = sum(process.is_alive() for process in processes)
    status = "RUNNING" if active else (
        "COMPLETED" if len(rows) == expected_records and not failures and duplicate_count == 0 else "FAILED"
    )
    payload = {
        "timestamp_utc": durability.utc_now(),
        "status": status,
        "completed_records": len(rows),
        "expected_records": expected_records,
        "completed_strict_full": sum(row.get("policy_name") == EXPECTED_POLICIES[0] for row in rows),
        "completed_streamingllm": sum(row.get("policy_name") == EXPECTED_POLICIES[1] for row in rows),
        "completed_h2o": sum(row.get("policy_name") == EXPECTED_POLICIES[2] for row in rows),
        "active_workers": active,
        "failure_count": len(failures),
        "duplicate_execution_keys": duplicate_count,
        "resume_skipped_records": resume_skipped,
        "elapsed_seconds": time.perf_counter() - started,
        "full_data_model_run_started": True,
        "strict_reproduction_ready": False,
    }
    durability.atomic_write_json(shard_root / "progress/global_progress.json", payload)
    durability.atomic_write_jsonl(
        shard_root / "records/records.jsonl", sorted(rows, key=lambda row: str(row["execution_key"]))
    )
    return payload


def _activate_stop(full_root: Path, shard_id: int, event: dict) -> None:
    detail = str(event.get("error", "worker reported an infrastructure/protocol failure"))
    reason = "oom" if "out of memory" in detail.lower() else "worker_durability_failure"
    write_global_stop(
        full_root / "control/GLOBAL_STOP.json",
        reason=reason,
        detail=detail,
        shard_id=shard_id,
        worker_id=event.get("worker_id") if type(event.get("worker_id")) is int else None,
    )


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.shared_prefill != "off":
        raise StageB4RuntimeError("shared GPU prefill must remain off")
    if not 10 <= args.heartbeat_seconds <= 60:
        raise StageB4RuntimeError("heartbeat interval must be between 10 and 60 seconds")
    output_root = Path(args.output_root).resolve()
    stop_path = output_root / "control/GLOBAL_STOP.json"
    check_global_stop(stop_path, checkpoint="array_element_before_prelaunch_verify")
    verify_submission_seal(output_root)
    shard_id, shard_root = _shard_root(output_root, args.array_index)
    check_global_stop(stop_path, checkpoint=f"shard_{shard_id}_before_model_load")
    binding = dry_run_artifact_consumer(shard_root, verify_artifacts=True)
    verify_runtime_manifest_seal(shard_root)
    condition_rows = read_jsonl(shard_root / "runtime_contract/runtime_condition_manifest.jsonl")
    expected_records = len(condition_rows)
    if expected_records != int(binding["logical_unit_count"]) * 3:
        raise StageB4RuntimeError("manifest-derived expected record count is inconsistent")
    existing = b3._load_existing(shard_root)
    if existing and not args.resume:
        raise StageB4RuntimeError("existing records require explicit --resume")
    resume_plan = plan_resume(condition_rows, existing)
    durability.atomic_write_json(shard_root / "progress/resume_plan.json", resume_plan)
    devices = b3._visible_devices(args.workers)
    context = mp.get_context("spawn")
    event_queue = context.Queue()
    processes = [
        context.Process(
            target=_worker_entry,
            args=(
                worker_id, devices[worker_id], str(shard_root), str(output_root), existing,
                args.heartbeat_seconds, event_queue,
            ),
            name=f"stage-b4-shard-{shard_id}-worker-{worker_id}",
        )
        for worker_id in range(args.workers)
    ]
    started = time.perf_counter()
    durability.atomic_write_json(shard_root / "progress/execution_start.json", {
        "timestamp_utc": durability.utc_now(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "shard_id": shard_id,
        "workers": 2,
        "assigned_devices": devices,
        "shared_prefill": False,
        "expected_records": expected_records,
        "resume_skipped_records": resume_plan["completed_execution_keys"],
    })
    check_global_stop(stop_path, checkpoint=f"shard_{shard_id}_before_worker_process_start")
    for process in processes:
        process.start()
    while any(process.is_alive() for process in processes):
        try:
            event = event_queue.get(timeout=5.0)
            if event.get("type") in {"record_failed", "worker_failed"}:
                _activate_stop(output_root, shard_id, event)
        except queue.Empty:
            pass
        _publish_progress(
            shard_root, processes, expected_records=expected_records, started=started,
            resume_skipped=int(resume_plan["completed_execution_keys"]),
        )
    for process in processes:
        process.join()
    progress = _publish_progress(
        shard_root, processes, expected_records=expected_records, started=started,
        resume_skipped=int(resume_plan["completed_execution_keys"]),
    )
    exit_codes = [process.exitcode for process in processes]
    durability.atomic_write_json(shard_root / "progress/worker_exit_report.json", {
        "timestamp_utc": durability.utc_now(), "worker_exit_codes": exit_codes,
        "global_status": progress["status"], "active_workers": 0,
    })
    if progress["status"] != "COMPLETED" or any(code != 0 for code in exit_codes):
        event = {"error": f"status={progress['status']} exit_codes={exit_codes}"}
        _activate_stop(output_root, shard_id, event)
        raise StageB4RuntimeError(f"full-data shard incomplete: {event['error']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except GlobalStopActive as exc:
        print(str(exc), flush=True)
        raise SystemExit(42)
    except Exception as exc:
        print(f"STAGE_B4_RUNTIME_FAILED error_type={type(exc).__name__} error={exc}", flush=True)
        try:
            recovered = parse_args()
            detail = f"{type(exc).__name__}: {exc}"
            lowered = detail.lower()
            if "seal" in lowered or "hash" in lowered or "contract mismatch" in lowered:
                reason = "runtime_source_seal_mismatch"
            elif "duplicate" in lowered or "unknown execution" in lowered:
                reason = "missing_or_duplicate_execution_key"
            elif "strict-full" in lowered:
                reason = "strict_full_reference_violation"
            elif "out of memory" in lowered:
                reason = "oom"
            elif "parser execution" in lowered:
                reason = "parser_execution_error"
            else:
                reason = "worker_durability_failure"
            write_global_stop(
                Path(recovered.output_root).resolve() / "control/GLOBAL_STOP.json",
                reason=reason, detail=detail, shard_id=recovered.array_index,
            )
        except Exception as stop_exc:
            print(f"STAGE_B4_GLOBAL_STOP_WRITE_FAILED error={stop_exc}", flush=True)
        raise

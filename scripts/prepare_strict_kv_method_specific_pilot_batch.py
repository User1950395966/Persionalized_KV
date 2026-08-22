"""Prepare and record an authorized strict-KV formal pilot batch submission."""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
from typing import Mapping, Sequence

from scripts import run_strict_kv_method_specific_pilot_50sample as pilot
from src.utils.io import read_json, read_jsonl, read_yaml, write_json


BATCH_1_INDICES = (0, 1, 2, 3)
BATCH_2_INDICES = (4, 5, 6, 7)
BATCH_3_INDICES = (8, 9)
BATCH_INDICES = {
    1: BATCH_1_INDICES,
    2: BATCH_2_INDICES,
    3: BATCH_3_INDICES,
}
ALL_INDICES = tuple(range(10))
UNSUBMITTED_INDICES = tuple(index for index in ALL_INDICES if index not in BATCH_1_INDICES)


class FormalPreparationError(RuntimeError):
    """Raised when a formal-pilot submission gate is not met."""


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Prepare or record Strict KV Method-Specific Pilot Batch 1.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--config", required=True)
    prepare.add_argument("--output-dir", required=True)
    prepare.add_argument("--smoke-dir", required=True)
    prepare.add_argument("--smoke-job-id", required=True)
    prepare.add_argument("--runner-type", choices=("single_gpu_legacy", "dual_gpu_durable_resume"), default="single_gpu_legacy")
    prepare.add_argument("--context-workers", type=int, default=1)
    prepare.add_argument("--old-formal-root")
    prepare.add_argument("--superseded-job-id")
    prepare.add_argument("--superseded-element", action="append", default=[])
    prepare.add_argument("--user", default=os.environ.get("USER", ""))
    prepare.add_argument("--array-concurrency", type=int, default=1)
    prepare.add_argument("--gpus", type=int, default=1)
    prepare.add_argument("--cpus", type=int, default=4)
    prepare.add_argument("--memory", default="128G")
    prepare.add_argument("--walltime", default="23:30:00")

    record = subparsers.add_parser("record-submission")
    record.add_argument("--output-dir", required=True)
    record.add_argument("--slurm-job-id", required=True)
    record.add_argument("--batch", type=int, choices=(1, 2, 3), default=1)
    record.add_argument("--array-concurrency", type=int, default=1)
    return parser.parse_args(argv)


def _run_command(command: Sequence[str]) -> str:
    result = subprocess.run(list(command), check=False, capture_output=True, text=True)
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or "no command output"
        raise FormalPreparationError(f"command failed: {command[0]}: {detail}")
    return result.stdout


def _smoke_gate(smoke_dir: Path, smoke_job_id: str, expected_records: int) -> dict:
    report_path = smoke_dir / "smoke_report.json"
    source_path = smoke_dir / "source_integrity_before.json"
    if not report_path.is_file() or not source_path.is_file():
        raise FormalPreparationError("smoke report or smoke source-integrity snapshot is missing")
    report = read_json(str(report_path))
    checks = dict((report.get("check") or {}).get("checks") or {})
    if (
        report.get("status") != "SMOKE_PASS"
        or (report.get("check") or {}).get("status") != "PASS"
        or int(report.get("record_count", -1)) != expected_records
        or int(report.get("expected_model_runs", -1)) != expected_records
        or not checks
        or not all(bool(value) for value in checks.values())
    ):
        raise FormalPreparationError("smoke verdict or smoke gate checks are not PASS")
    sacct = _run_command([
        "sacct", "-j", str(smoke_job_id), "--parsable2", "--noheader",
        "--format=JobIDRaw,State,ExitCode",
    ])
    main_row = None
    for line in sacct.splitlines():
        fields = line.split("|")
        if len(fields) >= 3 and fields[0] == str(smoke_job_id):
            main_row = {"job_id": fields[0], "state": fields[1], "exit_code": fields[2]}
            break
    if main_row is None or main_row["state"] != "COMPLETED" or main_row["exit_code"] != "0:0":
        raise FormalPreparationError("smoke Slurm state is not COMPLETED with exit code 0:0")
    return {
        "report_path": str(report_path.resolve()),
        "source_integrity_path": str(source_path.resolve()),
        "manifest_hash": report["manifest_hash"],
        "slurm": main_row,
        "checks": checks,
        "source_integrity": read_json(str(source_path)),
    }


def _queue_gate(user: str) -> list[dict]:
    output = _run_command(["squeue", "-u", user, "-h", "-o", "%i|%T|%j"])
    rows = []
    for line in output.splitlines():
        fields = line.split("|")
        if len(fields) == 3 and fields[0].strip():
            rows.append({"job_id": fields[0], "state": fields[1], "job_name": fields[2]})
    if rows:
        raise FormalPreparationError(f"BLOCKED_BY_CLUSTER_POLICY: active user jobs: {rows}")
    return rows


def _profile_cache_snapshot(preflight: Mapping[str, object]) -> dict:
    snapshot = {}
    for task, methods in dict(preflight.get("profile_cache_checks") or {}).items():
        for method, check in dict(methods or {}).items():
            path = Path(str(check.get("profile_cache_path", "")))
            frozen_path = Path(str(check.get("frozen_v2_profile_cache_path", "")))
            if (
                not path.is_file()
                or path.resolve() != frozen_path.resolve()
                or not bool(check.get("cache_reused_read_only"))
                or bool(check.get("profile_generation_called"))
            ):
                raise FormalPreparationError(f"profile cache gate failed for {task}/{method}")
            snapshot[f"{task}/{method}"] = {
                "path": str(path.resolve()),
                "sha256": pilot._sha256_file(path),
                "cache_reused_read_only": True,
                "profile_generation_called": False,
            }
    return snapshot


def _shard_plan(manifest: Mapping[str, object]) -> list[dict]:
    contexts = list(manifest.get("contexts") or [])
    plan = []
    for index, (task, method) in enumerate(
        (task, method) for task in pilot.TASKS for method in pilot.PROMPT_METHODS
    ):
        selected = [
            row for row in contexts
            if row.get("task") == task and row.get("prompt_method") == method
        ]
        keys = [str(row.get("sample_key")) for row in selected]
        if len(selected) != 50 or len(set(keys)) != 50:
            raise FormalPreparationError(f"formal shard {index} does not contain 50 unique locked contexts")
        plan.append({
            "shard_index": index,
            "task": task,
            "prompt_method": method,
            "planned_contexts": 50,
            "planned_runs": 350,
            "planned_aggregate_cells": 7,
            "sample_keys": keys,
        })
    if len(plan) != 10:
        raise FormalPreparationError("formal run plan must contain exactly ten task-method shards")
    return plan


def _atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    """Durably replace submission and provenance JSON artifacts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(dict(payload), handle, ensure_ascii=False, indent=2)
            handle.write(chr(10))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()

def _prepare(args) -> int:
    output_dir = Path(args.output_dir).resolve()
    smoke_dir = Path(args.smoke_dir).resolve()
    if output_dir.exists():
        raise FormalPreparationError("formal pilot output root already exists or is ambiguous")
    dual_runner = args.runner_type == "dual_gpu_durable_resume"
    expected_gpus = 2 if dual_runner else 1
    expected_workers = 2 if dual_runner else 1
    expected_smoke_records = 28 if dual_runner else 14
    if args.array_concurrency != 1 or args.gpus != expected_gpus or args.context_workers != expected_workers:
        raise FormalPreparationError("formal resources do not match the selected runner type")
    if args.cpus <= 0 or not str(args.memory).strip():
        raise FormalPreparationError("formal Batch 1 requires explicit positive CPU and memory settings")
    if str(args.walltime) > "23:59:59":
        raise FormalPreparationError("formal walltime exceeds 24 hours")
    if dual_runner and (not args.old_formal_root or not args.superseded_job_id):
        raise FormalPreparationError(
            "dual-GPU formal preparation requires --old-formal-root and --superseded-job-id"
        )

    smoke = _smoke_gate(smoke_dir, args.smoke_job_id, expected_smoke_records)
    queue_snapshot = _queue_gate(args.user)
    cfg = read_yaml(args.config)
    if pilot.stage_preflight(cfg, output_dir) != 0:
        raise FormalPreparationError("formal static preflight failed")
    preflight = read_json(str(output_dir / "preflight_report.json"))
    source = read_json(str(output_dir / "source_integrity_before.json"))
    if preflight.get("status") != "PILOT_PREFLIGHT_PASS":
        raise FormalPreparationError("formal preflight did not pass")
    if source.get("manifest_hash") != smoke["manifest_hash"]:
        raise FormalPreparationError("formal manifest hash differs from the passing smoke")
    for name, value in dict(smoke["source_integrity"].get("frozen_source_hashes") or {}).items():
        if source.get("frozen_source_hashes", {}).get(name) != value:
            raise FormalPreparationError(f"frozen source hash differs from smoke: {name}")

    manifest = read_json(str(output_dir / "pilot_manifest.json"))
    shards = _shard_plan(manifest)
    profile_caches = _profile_cache_snapshot(preflight)
    submitted = [row for row in shards if row["shard_index"] in BATCH_1_INDICES]
    if len(submitted) != 4 or sum(row["planned_runs"] for row in submitted) != 1400:
        raise FormalPreparationError("Batch 1 does not plan exactly four shards and 1400 runs")
    if sum(row["planned_aggregate_cells"] for row in submitted) != 28:
        raise FormalPreparationError("Batch 1 does not plan exactly 28 aggregate cells")

    resources = {
        "array_range": "0-3%1",
        "array_concurrency": args.array_concurrency,
        "gpus_per_array_task": args.gpus,
        "runner_type": args.runner_type,
        "context_workers": args.context_workers,
        "shared_prefill_mode": "off",
        "incremental_record_persistence": dual_runner,
        "safe_resume": dual_runner,
        "cpus_per_task": args.cpus,
        "memory": args.memory,
        "walltime": args.walltime,
    }
    run_plan = {
        "pilot_type": "strict_kv_method_specific_pilot_50sample",
        "manifest_hash": manifest["manifest_sha256"],
        "full_pilot": {"planned_shards": 10, "planned_contexts": 500, "planned_runs": 3500, "planned_aggregate_cells": 70},
        "batch_1": {"submitted_indices": list(BATCH_1_INDICES), "planned_runs": 1400, "planned_aggregate_cells": 28},
        "future_batches": {"batch_2_indices": [4, 5, 6, 7], "batch_3_indices": [8, 9]},
        "resources": resources,
        "shards": shards,
    }
    write_json(str(output_dir / "run_plan.json"), run_plan)
    write_json(str(output_dir / "frozen_manifest_snapshot.json"), {
        "manifest": manifest,
        "smoke_source_integrity": smoke["source_integrity"],
        "formal_source_integrity": source,
        "profile_cache_hashes": profile_caches,
    })
    write_json(str(output_dir / "frozen_hashes.json"), source)
    write_json(str(output_dir / "runner_version.json"), {
        "runner_type": args.runner_type, "dual_worker_runner_sha256": pilot._sha256_file(Path("scripts/run_strict_kv_method_specific_pilot_dual_worker.py")), "shared_prefill_mode": "off",
    })
    if dual_runner:
        old_root = Path(args.old_formal_root).resolve()
        if not old_root.is_dir():
            raise FormalPreparationError("preserved old formal root is missing")
        superseded_job_id = str(args.superseded_job_id)
        supersession = {
            "old_parent_job_id": superseded_job_id,
            "old_submission_status": "SUPERSEDED_BY_DUAL_GPU_DURABLE_RUNNER",
            "supersession_reason": "replaced_by_validated_dual_gpu_durable_runner",
            "cancelled_elements": list(args.superseded_element),
            "old_results_reused": False,
            "old_records_mixed_into_new_run": False,
            "replacement_smoke_job_id": args.smoke_job_id,
            "replacement_smoke_verdict": "SMOKE_PASS",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        write_json(
            str(old_root / "supersession" / f"job_{superseded_job_id}_superseded.json"),
            supersession,
        )
        write_json(str(output_dir / "provenance" / f"engineering_smoke_{args.smoke_job_id}.json"), smoke)
        write_json(
            str(output_dir / "provenance" / f"superseded_job_{superseded_job_id}.json"),
            supersession,
        )
    write_json(str(output_dir / "submission_manifest.json"), {
        "status": "PREPARED",
        "pilot_type": run_plan["pilot_type"],
        "smoke": {key: value for key, value in smoke.items() if key != "source_integrity"},
        "preflight_status": preflight["status"],
        "manifest_hash": manifest["manifest_sha256"],
        "queue_snapshot": queue_snapshot,
        "total_planned_runs": 3500,
        "total_planned_records": 3500,
        "total_planned_aggregate_cells": 70,
        "total_planned_shards": 10,
        "submitted_indices": list(BATCH_1_INDICES),
        "unsubmitted_indices": list(UNSUBMITTED_INDICES),
        "submitted_planned_runs": 1400,
        "submitted_planned_aggregate_cells": 28,
        "submitted_planned_records": 1400,
        "resources": resources,
        "runner_type": args.runner_type,
        "shared_prefill_mode": "off",
        "incremental_record_persistence": bool(dual_runner),
        "safe_resume": bool(dual_runner),
        "resume_status": "SUPPORTED" if dual_runner else "NOT_SUPPORTED",
        "batch_1_submitted": False,
        "formal_pilot_started": False,
        "batch_2_submitted": False,
        "batch_3_submitted": False,
        "global_aggregation_started": False,
    })
    print(f"status=FORMAL_PILOT_PREPARED output_dir={output_dir} batch_1_runs=1400")
    return 0


def _record_submission(args) -> int:
    output_dir = Path(args.output_dir).resolve()
    path = output_dir / "submission_manifest.json"
    if not path.is_file():
        raise FormalPreparationError("submission manifest is missing")
    manifest = read_json(str(path))
    if manifest.get("status") != "PREPARED" or manifest.get("formal_pilot_started"):
        raise FormalPreparationError("formal output root is not in a recordable prepared state")
    if args.array_concurrency != 1:
        raise FormalPreparationError("recorded Batch 1 concurrency must be one")
    timestamp = datetime.now(timezone.utc).isoformat()
    resources = dict(manifest.get("resources") or {})
    if resources.get("runner_type") == "dual_gpu_durable_resume" and (
        resources.get("gpus_per_array_task") != 2
        or resources.get("context_workers") != 2
        or resources.get("shared_prefill_mode") != "off"
        or not resources.get("incremental_record_persistence")
        or not resources.get("safe_resume")
    ):
        raise FormalPreparationError("prepared dual-GPU resource contract is invalid")
    manifest.update({
        "status": "SUBMITTED",
        "slurm_job_id": str(args.slurm_job_id),
        "submitted_at_utc": timestamp,
        "formal_pilot_started": True,
        "batch_1_submitted": True,
        "artifact_readiness": "FORMAL_PILOT_DUAL_GPU_BATCH_1_SUBMITTED" if resources.get("runner_type") == "dual_gpu_durable_resume" else "FORMAL_PILOT_BATCH_1_SUBMITTED",
    })
    write_json(str(path), manifest)
    batch_status = {
        "pilot_type": "strict_kv_method_specific_pilot_50sample",
        "runner_type": resources.get("runner_type", "single_gpu_legacy"),
        "total_planned_runs": 3500,
        "total_planned_records": 3500,
        "total_planned_aggregate_cells": 70,
        "total_planned_shards": 10,
        "submitted_batch": 1,
        "submitted_indices": list(BATCH_1_INDICES),
        "unsubmitted_indices": list(UNSUBMITTED_INDICES),
        "submitted_planned_runs": 1400,
        "submitted_planned_records": 1400,
        "submitted_planned_aggregate_cells": 28,
        "slurm_job_id": str(args.slurm_job_id),
        "array_concurrency": 1,
        "array_range": "0-3",
        "gpus_per_task": resources.get("gpus_per_array_task"),
        "context_workers": resources.get("context_workers"),
        "shared_prefill_mode": resources.get("shared_prefill_mode"),
        "incremental_record_persistence": bool(resources.get("incremental_record_persistence")),
        "safe_resume": bool(resources.get("safe_resume")),
        "formal_pilot_started": True,
        "batch_1_submitted": True,
        "batch_1_completed": False,
        "batch_2_submitted": False,
        "batch_3_submitted": False,
        "global_aggregation_started": False,
        "strict_reproduction_ready": False,
        "resume_status": "SUPPORTED" if resources.get("safe_resume") else "NOT_SUPPORTED",
        "submitted_at_utc": timestamp,
    }
    write_json(str(output_dir / "batch_status" / "batch_1_submission.json"), batch_status)
    write_json(str(output_dir / "readiness.json"), {
        "state": manifest["artifact_readiness"],
        "status": "SUBMITTED",
        "formal_strict_names_unlocked": False,
        "strict_reproduction_ready": False,
        "pending": ["Wait for Batch 1 completion before any Batch 2 submission or aggregation."],
    })
    print(f"status={manifest['artifact_readiness']} output_dir={output_dir} job_id={args.slurm_job_id}")
    return 0


def _completed_batch_summary(output_dir: Path, indices: Sequence[int], batch: int) -> list[dict]:
    """Validate canonical artifacts for a completed formal batch."""
    run_plan_path = output_dir / "run_plan.json"
    if not run_plan_path.is_file():
        raise FormalPreparationError("formal run plan is missing")
    plan_rows = list(read_json(str(run_plan_path)).get("shards") or [])
    by_index = {int(row["shard_index"]): dict(row) for row in plan_rows}
    if len(by_index) != 10 or sorted(by_index) != list(ALL_INDICES):
        raise FormalPreparationError("formal run plan does not contain ten unique shard indices")

    summary = []
    for index in indices:
        plan = by_index[index]
        task_slug = str(plan["task"]).lower().replace("-", "")
        shard_dir = output_dir / "shards" / f'shard_{index:02d}_{task_slug}_{plan["prompt_method"]}'
        report_path = shard_dir / "shard_report.json"
        progress_path = shard_dir / "progress.json"
        records_path = shard_dir / "records.jsonl"
        if not report_path.is_file() or not progress_path.is_file() or not records_path.is_file():
            raise FormalPreparationError(f"Batch {batch} shard {index} is missing canonical completion artifacts")
        report = read_json(str(report_path))
        progress = read_json(str(progress_path))
        records = read_jsonl(str(records_path))
        check = dict(report.get("shard_check") or {})
        checks = dict(check.get("checks") or {})
        expected_records = int(plan["planned_runs"])
        if (
            report.get("status") != "PASS"
            or int(report.get("record_count", -1)) != expected_records
            or int(report.get("failure_count", -1)) != 0
            or int(report.get("aggregate_cell_count", -1)) != int(plan["planned_aggregate_cells"])
            or check.get("status") != "PASS"
            or int(check.get("actual_records", -1)) != expected_records
            or not checks
            or not all(bool(value) for value in checks.values())
            or len(records) != expected_records
            or progress.get("status") != "COMPLETED"
            or int(progress.get("active_workers", -1)) != 0
            or int(progress.get("completed_workers", -1)) != 2
            or int(progress.get("failed_workers", -1)) != 0
            or int(progress.get("completed_records", -1)) != expected_records
            or int(progress.get("expected_records", -1)) != expected_records
            or int(progress.get("missing_records", -1)) != 0
            or int(progress.get("duplicate_records", -1)) != 0
            or int(progress.get("conflicting_duplicate_records", -1)) != 0
            or int(progress.get("partial_tail_records", -1)) != 0
        ):
            raise FormalPreparationError(f"Batch {batch} shard {index} does not satisfy the completion gate")
        summary.append({
            "shard_index": index,
            "task": plan["task"],
            "prompt_method": plan["prompt_method"],
            "records": expected_records,
            "aggregate_cells": int(plan["planned_aggregate_cells"]),
        })
    return summary


def _record_batch_2_submission(args) -> int:
    output_dir = Path(args.output_dir).resolve()
    path = output_dir / "submission_manifest.json"
    if not path.is_file():
        raise FormalPreparationError("submission manifest is missing")
    manifest = read_json(str(path))
    if (
        manifest.get("status") != "SUBMITTED"
        or not manifest.get("formal_pilot_started")
        or not manifest.get("batch_1_submitted")
        or manifest.get("batch_2_submitted")
    ):
        raise FormalPreparationError("formal output root is not eligible for a one-time Batch 2 submission")
    if args.array_concurrency != 1:
        raise FormalPreparationError("recorded Batch 2 concurrency must be one")
    if {int(index) for index in manifest.get("submitted_indices") or []} != set(BATCH_1_INDICES):
        raise FormalPreparationError("submission manifest does not retain the canonical Batch 1 index set")

    resources = dict(manifest.get("resources") or {})
    if (
        resources.get("runner_type") != "dual_gpu_durable_resume"
        or resources.get("gpus_per_array_task") != 2
        or resources.get("context_workers") != 2
        or resources.get("shared_prefill_mode") != "off"
        or not resources.get("incremental_record_persistence")
        or not resources.get("safe_resume")
    ):
        raise FormalPreparationError("prepared dual-GPU resource contract is invalid")

    batch_one_summary = _completed_batch_summary(output_dir, BATCH_1_INDICES, 1)
    run_plan = read_json(str(output_dir / "run_plan.json"))
    plan_by_index = {int(row["shard_index"]): dict(row) for row in run_plan.get("shards") or []}
    batch_two = [plan_by_index.get(index) for index in BATCH_2_INDICES]
    if any(row is None for row in batch_two):
        raise FormalPreparationError("Batch 2 shard mapping is incomplete")
    if (
        any(int(row["planned_contexts"]) != 50 or int(row["planned_runs"]) != 350 for row in batch_two)
        or sum(int(row["planned_runs"]) for row in batch_two) != 1400
        or sum(int(row["planned_aggregate_cells"]) for row in batch_two) != 28
    ):
        raise FormalPreparationError("Batch 2 does not retain the frozen 1400-record / 28-cell plan")

    for row in batch_two:
        task_slug = str(row["task"]).lower().replace("-", "")
        records_path = output_dir / "shards" / f'shard_{int(row["shard_index"]):02d}_{task_slug}_{row["prompt_method"]}' / "records.jsonl"
        if records_path.exists():
            raise FormalPreparationError(f'Batch 2 shard {row["shard_index"]} already has records and cannot be mixed into a new submission')

    timestamp = datetime.now(timezone.utc).isoformat()
    submitted_indices = list(BATCH_1_INDICES + BATCH_2_INDICES)
    unsubmitted_indices = [index for index in ALL_INDICES if index not in submitted_indices]
    manifest.update({
        "status": "SUBMITTED",
        "batch_1_completed": True,
        "batch_2_submitted": True,
        "batch_2_slurm_job_id": str(args.slurm_job_id),
        "latest_slurm_job_id": str(args.slurm_job_id),
        "latest_submitted_at_utc": timestamp,
        "submitted_indices": submitted_indices,
        "unsubmitted_indices": unsubmitted_indices,
        "submitted_planned_runs": 2800,
        "submitted_planned_records": 2800,
        "submitted_planned_aggregate_cells": 56,
        "artifact_readiness": "FORMAL_PILOT_DUAL_GPU_BATCH_2_SUBMITTED",
    })
    _atomic_write_json(path, manifest)

    batch_status = {
        "pilot_type": "strict_kv_method_specific_pilot_50sample",
        "runner_type": "dual_gpu_two_context_workers_durable_resume",
        "submitted_batch": 2,
        "submitted_indices": list(BATCH_2_INDICES),
        "unsubmitted_indices": unsubmitted_indices,
        "submitted_planned_records": 1400,
        "submitted_planned_aggregate_cells": 28,
        "cumulative_submitted_records": 2800,
        "cumulative_submitted_aggregate_cells": 56,
        "total_planned_records": 3500,
        "total_planned_aggregate_cells": 70,
        "slurm_job_id": str(args.slurm_job_id),
        "array_range": "4-7",
        "array_concurrency": 1,
        "gpus_per_task": 2,
        "context_workers": 2,
        "shared_prefill_mode": "off",
        "incremental_record_persistence": True,
        "safe_resume": True,
        "batch_1_completed": True,
        "batch_2_submitted": True,
        "batch_2_completed": False,
        "batch_3_submitted": False,
        "global_aggregation_started": False,
        "strict_reproduction_ready": False,
        "batch_1_completion_summary": batch_one_summary,
        "submitted_at_utc": timestamp,
    }
    _atomic_write_json(output_dir / "batch_status" / "batch_2_submission.json", batch_status)
    _atomic_write_json(output_dir / "readiness.json", {
        "state": manifest["artifact_readiness"],
        "status": "SUBMITTED",
        "formal_strict_names_unlocked": False,
        "strict_reproduction_ready": False,
        "pending": ["Wait for Batch 2 completion before any Batch 3 submission or aggregation."],
    })
    print(f'status={manifest["artifact_readiness"]} output_dir={output_dir} job_id={args.slurm_job_id}')
    return 0


def _record_batch_3_submission(args) -> int:
    output_dir = Path(args.output_dir).resolve()
    path = output_dir / "submission_manifest.json"
    if not path.is_file():
        raise FormalPreparationError("submission manifest is missing")
    manifest = read_json(str(path))
    if (
        manifest.get("status") != "SUBMITTED"
        or not manifest.get("formal_pilot_started")
        or not manifest.get("batch_1_submitted")
        or not manifest.get("batch_2_submitted")
        or manifest.get("batch_3_submitted")
    ):
        raise FormalPreparationError("formal output root is not eligible for a one-time Batch 3 submission")
    if args.array_concurrency != 1:
        raise FormalPreparationError("recorded Batch 3 concurrency must be one")
    expected_prior_indices = set(BATCH_1_INDICES + BATCH_2_INDICES)
    if {int(index) for index in manifest.get("submitted_indices") or []} != expected_prior_indices:
        raise FormalPreparationError("submission manifest does not retain the canonical Batch 1 and Batch 2 index sets")

    resources = dict(manifest.get("resources") or {})
    if (
        resources.get("runner_type") != "dual_gpu_durable_resume"
        or resources.get("gpus_per_array_task") != 2
        or resources.get("context_workers") != 2
        or resources.get("shared_prefill_mode") != "off"
        or not resources.get("incremental_record_persistence")
        or not resources.get("safe_resume")
    ):
        raise FormalPreparationError("prepared dual-GPU resource contract is invalid")

    batch_two_summary = _completed_batch_summary(output_dir, BATCH_2_INDICES, 2)
    run_plan = read_json(str(output_dir / "run_plan.json"))
    plan_by_index = {int(row["shard_index"]): dict(row) for row in run_plan.get("shards") or []}
    batch_three = [plan_by_index.get(index) for index in BATCH_3_INDICES]
    if any(row is None for row in batch_three):
        raise FormalPreparationError("Batch 3 shard mapping is incomplete")
    if (
        any(int(row["planned_contexts"]) != 50 or int(row["planned_runs"]) != 350 for row in batch_three)
        or sum(int(row["planned_runs"]) for row in batch_three) != 700
        or sum(int(row["planned_aggregate_cells"]) for row in batch_three) != 14
    ):
        raise FormalPreparationError("Batch 3 does not retain the frozen 700-record / 14-cell plan")

    for row in batch_three:
        task_slug = str(row["task"]).lower().replace("-", "")
        shard_name = "shard_{:02d}_{}_{}".format(int(row["shard_index"]), task_slug, row["prompt_method"])
        records_path = output_dir / "shards" / shard_name / "records.jsonl"
        if records_path.exists():
            raise FormalPreparationError("Batch 3 shard {} already has records and cannot be mixed into a new submission".format(row["shard_index"]))

    timestamp = datetime.now(timezone.utc).isoformat()
    submitted_indices = list(ALL_INDICES)
    batch_two_completion = {
        "completed_batch": 2,
        "status": "COMPLETED",
        "slurm_job_id": str(manifest.get("batch_2_slurm_job_id", "")),
        "completed_indices": list(BATCH_2_INDICES),
        "completed_records": 1400,
        "completed_aggregate_cells": 28,
        "completion_summary": batch_two_summary,
        "timestamp_utc": timestamp,
    }
    _atomic_write_json(output_dir / "batch_status" / "batch_2_completion.json", batch_two_completion)
    manifest.update({
        "status": "SUBMITTED",
        "batch_1_completed": True,
        "batch_2_completed": True,
        "batch_3_submitted": True,
        "batch_3_slurm_job_id": str(args.slurm_job_id),
        "latest_slurm_job_id": str(args.slurm_job_id),
        "latest_submitted_at_utc": timestamp,
        "submitted_indices": submitted_indices,
        "unsubmitted_indices": [],
        "submitted_planned_runs": 3500,
        "submitted_planned_records": 3500,
        "submitted_planned_aggregate_cells": 70,
        "artifact_readiness": "FORMAL_PILOT_DUAL_GPU_BATCH_3_SUBMITTED",
    })
    _atomic_write_json(path, manifest)

    batch_status = {
        "pilot_type": "strict_kv_method_specific_pilot_50sample",
        "runner_type": "dual_gpu_two_context_workers_durable_resume",
        "submitted_batch": 3,
        "submitted_indices": list(BATCH_3_INDICES),
        "unsubmitted_indices": [],
        "submitted_planned_records": 700,
        "submitted_planned_aggregate_cells": 14,
        "cumulative_submitted_records": 3500,
        "cumulative_submitted_aggregate_cells": 70,
        "total_planned_records": 3500,
        "total_planned_aggregate_cells": 70,
        "slurm_job_id": str(args.slurm_job_id),
        "array_range": "8-9",
        "array_concurrency": 1,
        "gpus_per_task": 2,
        "context_workers": 2,
        "shared_prefill_mode": "off",
        "incremental_record_persistence": True,
        "safe_resume": True,
        "batch_1_completed": True,
        "batch_2_completed": True,
        "batch_3_submitted": True,
        "batch_3_completed": False,
        "global_aggregation_started": False,
        "strict_reproduction_ready": False,
        "batch_2_completion_summary": batch_two_summary,
        "submitted_at_utc": timestamp,
    }
    _atomic_write_json(output_dir / "batch_status" / "batch_3_submission.json", batch_status)
    _atomic_write_json(output_dir / "readiness.json", {
        "state": manifest["artifact_readiness"],
        "status": "SUBMITTED",
        "formal_strict_names_unlocked": False,
        "strict_reproduction_ready": False,
        "pending": ["Wait for Batch 3 completion before global aggregation."],
    })
    print("status={} output_dir={} job_id={}".format(manifest["artifact_readiness"], output_dir, args.slurm_job_id))
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.command == "prepare":
        return _prepare(args)
    if args.batch == 2:
        return _record_batch_2_submission(args)
    if args.batch == 3:
        return _record_batch_3_submission(args)
    return _record_submission(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"status=FORMAL_PILOT_SUBMISSION_BLOCKED error_type={type(exc).__name__} error={exc}", file=sys.stderr)
        raise

"""Prepare and record an authorized strict-KV formal pilot batch submission."""
from __future__ import annotations

import argparse
import os
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
from typing import Mapping, Sequence

from scripts import run_strict_kv_method_specific_pilot_50sample as pilot
from src.utils.io import read_json, read_jsonl, read_yaml, write_json


BATCH_1_INDICES = (0, 1, 2, 3)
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


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.command == "prepare":
        return _prepare(args)
    return _record_submission(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"status=FORMAL_PILOT_SUBMISSION_BLOCKED error_type={type(exc).__name__} error={exc}", file=sys.stderr)
        raise

#!/usr/bin/env python3
"""Run isolated, durable Stage B proper-style profile artifacts.

This runner is intentionally incapable of writing the frozen
``profile_cache_proper_style_pag_v2`` cache.  Stage B.2A uses it only with a
15--25 unit smoke manifest; a reviewed later stage must explicitly opt into a
larger manifest.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.kv.full_kv import FullKVPolicy
from src.models.hf_lm_wrapper import HFLMWrapper
from src.stage_b.profile_artifacts import (
    PRIMARY_TASKS,
    ProfileArtifactError,
    atomic_write_json,
    base_generation_metadata,
    completion_is_valid,
    generated_profile_validation,
    read_jsonl,
    reject_formal_cache_root,
    sha_obj,
    tokenize_profile_prompt,
    utc_now,
    validate_unit_prompt,
    validate_unit_schema,
    staged_commit_profile,
)
from src.utils.seed import set_seed


RUNNER_VERSION = "stage_b2_profile_generation_runner_v1"


class StopRequested(RuntimeError):
    pass


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Durable isolated Stage B profile artifact runner")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--task-filter", choices=PRIMARY_TASKS)
    parser.add_argument("--generation-unit-id", action="append", default=[])
    parser.add_argument("--max-units", type=int, default=None)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--allow-larger-manifest", action="store_true")
    parser.add_argument("--worker-id", type=int, choices=(0, 1), default=None)
    parser.add_argument("--progress-path", type=Path)
    parser.add_argument("--heartbeat-path", type=Path)
    parser.add_argument("--expected-manifest-sha256", default="")
    return parser.parse_args(argv)


def git_commit(repo: Path) -> str:
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def load_units(args: argparse.Namespace) -> list[dict]:
    manifest = args.manifest.resolve()
    if not manifest.is_file():
        raise ProfileArtifactError(f"generation manifest is absent: {manifest}")
    actual_sha = __import__("hashlib").sha256(manifest.read_bytes()).hexdigest()
    if args.expected_manifest_sha256 and actual_sha != args.expected_manifest_sha256:
        raise ProfileArtifactError("generation manifest SHA256 differs from the frozen submission value")
    units = read_jsonl(manifest)
    if args.task_filter:
        units = [unit for unit in units if unit.get("task") == args.task_filter]
    requested_ids = set(args.generation_unit_id or [])
    if requested_ids:
        units = [unit for unit in units if unit.get("generation_unit_id") in requested_ids]
        if {unit.get("generation_unit_id") for unit in units} != requested_ids:
            raise ProfileArtifactError("one or more requested generation_unit_id values are absent")
    units.sort(key=lambda unit: (str(unit.get("task")), str(unit.get("user_id")), str(unit.get("generation_unit_id"))))
    if args.max_units is not None:
        if args.max_units <= 0:
            raise ProfileArtifactError("--max-units must be positive")
        units = units[: args.max_units]
    if not units:
        raise ProfileArtifactError("no generation units selected")
    unit_ids = [str(unit.get("generation_unit_id")) for unit in units]
    resume_keys = [str(unit.get("resume_key")) for unit in units]
    if len(unit_ids) != len(set(unit_ids)) or len(resume_keys) != len(set(resume_keys)):
        raise ProfileArtifactError("generation manifest has duplicate unit or resume keys")
    for unit in units:
        validate_unit_schema(unit)
        validate_unit_prompt(unit)
    config_hashes = {str(unit["generation_config_sha256"]) for unit in units}
    if len(config_hashes) != 1:
        raise ProfileArtifactError("selected units do not share one frozen generation config")
    return units


def dry_run_report(units: list[dict], output_root: Path, repo: Path, args: argparse.Namespace) -> dict:
    reject_formal_cache_root(output_root, repo)
    token_hashes = [str(unit["profile_prompt_token_ids_sha256"]) for unit in units]
    return {
        "schema_version": 1,
        "runner_version": RUNNER_VERSION,
        "status": "PASS",
        "dry_run": True,
        "unit_count": len(units),
        "tasks": sorted({str(unit["task"]) for unit in units}),
        "resume_keys_unique": len({str(unit["resume_key"]) for unit in units}) == len(units),
        "formal_cache_write_rejected": True,
        "profile_prompt_hashes_present": all(bool(unit.get("profile_prompt_text_sha256")) for unit in units),
        "profile_prompt_token_hashes_present": all(bool(value) for value in token_hashes),
        "generation_config_sha256": units[0]["generation_config_sha256"],
        "worker_id": args.worker_id,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "progress_path": str((args.progress_path or output_root / "progress.json").resolve()),
        "heartbeat_path": str((args.heartbeat_path or output_root / "heartbeat.json").resolve()),
    }


def write_runtime_state(
    output_root: Path,
    *,
    status: str,
    total: int,
    completed: int,
    failed: int,
    active: int,
    current: str | None = None,
    worker_id: int | None = None,
    progress_path: Path | None = None,
    heartbeat_path: Path | None = None,
) -> None:
    payload = {
        "schema_version": 1,
        "runner_version": RUNNER_VERSION,
        "status": status,
        "updated_at": utc_now(),
        "expected_records": total,
        "expected_units": total,
        "completed_records": completed,
        "completed_units": completed,
        "valid_units": completed,
        "failed_records": failed,
        "failed_units": failed,
        "skipped_units": 0,
        "missing_records": max(0, total - completed - failed),
        "missing_units": max(0, total - completed - failed),
        "active_workers": active,
        "current_generation_unit_id": current,
        "last_completed_generation_unit_id": current if completed else None,
        "worker_id": worker_id,
        "safe_resume": True,
        "incremental_persistence": True,
    }
    atomic_write_json(progress_path or output_root / "progress.json", payload)
    atomic_write_json(heartbeat_path or output_root / "heartbeat.json", {
        "schema_version": 1,
        "runner_version": RUNNER_VERSION,
        "timestamp": payload["updated_at"],
        "status": status,
        "active_workers": active,
        "current_generation_unit_id": current,
        "worker_id": worker_id,
        "hostname": os.uname().nodename,
        "pid": os.getpid(),
    })


def _failure(output_root: Path, unit: dict, stage: str, exc: BaseException) -> None:
    path = output_root / "failures" / f"{unit['generation_unit_id']}.json"
    if path.exists():
        prior = json.loads(path.read_text(encoding="utf-8"))
        if prior.get("generation_unit_id") == unit["generation_unit_id"]:
            return
        raise ProfileArtifactError("failure path collision")
    atomic_write_json(path, {
        "schema_version": 1,
        "runner_version": RUNNER_VERSION,
        "generation_unit_id": unit["generation_unit_id"],
        "task": unit["task"],
        "profile_cache_key": unit["profile_cache_key"],
        "failure_stage": stage,
        "exception_type": type(exc).__name__,
        "exception_message": str(exc),
        "retry_count": 0,
        "last_heartbeat": utc_now(),
        "partial_artifact_paths": [],
        "safe_to_resume": True,
    })


def execute(units: list[dict], output_root: Path, repo: Path, args: argparse.Namespace) -> int:
    if len(units) > 25 and not args.allow_larger_manifest:
        raise ProfileArtifactError("runner refuses more than 25 units without an explicit later-stage authorization")
    reject_formal_cache_root(output_root, repo)
    output_root.mkdir(parents=True, exist_ok=True)
    model_path = Path(str(units[0]["profile_model"])).resolve()
    if not model_path.is_dir():
        raise ProfileArtifactError(f"profile model path is unavailable: {model_path}")
    config = dict(units[0].get("generation_config") or {})
    required = {"max_new_tokens": 192, "do_sample": False, "temperature": 0.0, "top_p": 1.0}
    if {key: config.get(key) for key in required} != required:
        raise ProfileArtifactError("runner received a generation config other than the frozen greedy profile config")
    set_seed(int(units[0].get("random_seed", 42)))
    stop_requested = {"value": False}

    def stop_handler(signum, _frame):
        stop_requested["value"] = True
        raise StopRequested(f"signal {signum} received")

    signal.signal(signal.SIGTERM, stop_handler)
    signal.signal(signal.SIGINT, stop_handler)
    progress_path = (args.progress_path or output_root / "progress.json").resolve()
    heartbeat_path = (args.heartbeat_path or output_root / "heartbeat.json").resolve()
    state_kwargs = {
        "worker_id": args.worker_id,
        "progress_path": progress_path,
        "heartbeat_path": heartbeat_path,
    }
    write_runtime_state(output_root, status="RUNNING", total=len(units), completed=0, failed=0, active=1, **state_kwargs)
    wrapper = None
    completed = failed = 0
    try:
        wrapper = HFLMWrapper({
            "path": str(model_path),
            "dtype": "bfloat16",
            "device": "cuda",
            "max_new_tokens": int(config["max_new_tokens"]),
            "temperature": float(config["temperature"]),
            "top_p": float(config["top_p"]),
            "do_sample": bool(config["do_sample"]),
            "attn_implementation": "sdpa",
        })
        for unit in units:
            if stop_requested["value"]:
                raise StopRequested("interrupted before next unit")
            if completion_is_valid(unit, output_root):
                completed += 1
                write_runtime_state(output_root, status="RUNNING", total=len(units), completed=completed, failed=failed, active=1, current=str(unit["generation_unit_id"]), **state_kwargs)
                continue
            write_runtime_state(output_root, status="RUNNING", total=len(units), completed=completed, failed=failed, active=1, current=str(unit["generation_unit_id"]), **state_kwargs)
            started_at = utc_now()
            try:
                prompt = validate_unit_prompt(unit)
                token_ids, _ = tokenize_profile_prompt(wrapper.tokenizer, prompt)
                if sha_obj(token_ids) != unit["profile_prompt_token_ids_sha256"]:
                    raise ProfileArtifactError("runtime token IDs differ from the frozen token artifact")
                if len(token_ids) != int(unit["profile_prompt_token_count"]):
                    raise ProfileArtifactError("runtime prompt token count differs from the frozen token artifact")
                raw_generation, stats = wrapper.generate_with_policy(prompt, FullKVPolicy())
                validation = generated_profile_validation(raw_generation, prompt)
                if validation["validation_status"] != "VALID":
                    raise ProfileArtifactError(validation["validation_status"])
                finished_at = utc_now()
                stats = dict(stats)
                stats.update({"device": str(wrapper.model_device), "dtype": "bfloat16"})
                metadata = base_generation_metadata(
                    unit, len(token_ids), sha_obj(token_ids), raw_generation, validation, stats,
                    started_at, finished_at, git_commit(repo),
                )
                metadata["worker_id"] = args.worker_id
                staged_commit_profile(output_root, unit, raw_generation, validation, metadata)
                atomic_write_json(output_root / "records" / f"{unit['generation_unit_id']}.json", metadata)
                completed += 1
            except StopRequested:
                raise
            except Exception as exc:  # Failure isolation is intentional for an auditable smoke.
                _failure(output_root, unit, "generation_or_validation", exc)
                failed += 1
            write_runtime_state(output_root, status="RUNNING", total=len(units), completed=completed, failed=failed, active=1, current=str(unit["generation_unit_id"]), **state_kwargs)
    except StopRequested as exc:
        write_runtime_state(output_root, status="INTERRUPTED", total=len(units), completed=completed, failed=failed, active=0, **state_kwargs)
        print(json.dumps({"status": "INTERRUPTED", "reason": str(exc), "completed": completed, "failed": failed}, sort_keys=True))
        return 130
    finally:
        if wrapper is not None:
            del wrapper
    final_status = "COMPLETED" if failed == 0 and completed == len(units) else "FAILED"
    write_runtime_state(output_root, status=final_status, total=len(units), completed=completed, failed=failed, active=0, **state_kwargs)
    atomic_write_json(output_root / "run_summary.json", {
        "schema_version": 1,
        "runner_version": RUNNER_VERSION,
        "status": final_status,
        "expected_records": len(units),
        "completed_records": completed,
        "failed_records": failed,
        "full_profile_generation": bool(args.allow_larger_manifest),
        "formal_cache_write": False,
        "strict_kv_runner_called": False,
        "worker_id": args.worker_id,
    })
    print(json.dumps({"status": final_status, "completed": completed, "failed": failed, "output_root": str(output_root)}, sort_keys=True))
    return 0 if final_status == "COMPLETED" else 1


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo = Path(__file__).resolve().parents[1]
    units = load_units(args)
    if args.dry_run:
        print(json.dumps(dry_run_report(units, args.output_root.resolve(), repo, args), sort_keys=True))
        return 0
    return execute(units, args.output_root.resolve(), repo, args)


if __name__ == "__main__":
    raise SystemExit(main())

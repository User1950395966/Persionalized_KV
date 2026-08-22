#!/usr/bin/env python3
"""Run, validate, and hand off one frozen Stage B.4 shard."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from src.stage_b4.chain import (
    CHAIN_INDEX_END,
    ChainContractError,
    ChainStateStore,
    SHARD_PLAN_SHA256,
    atomic_write_json,
    complete_successor_submission,
    load_chain_mapping,
    mark_shard_pass,
    parse_job_ids,
    reserve_successor,
    resume_command,
    sha256_file,
    successor_command,
    utc_now,
    validate_chain_index,
    verify_chain_seal,
)
from src.stage_b4.global_stop import GlobalStopActive, check_global_stop, write_global_stop
from src.stage_b4.prelaunch import verify_submission_seal
from src.stage_b4.shard_validator import validate_shard


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-data-root", required=True)
    parser.add_argument("--correction-root", required=True)
    parser.add_argument("--chain-index", default=os.environ.get("CHAIN_INDEX"))
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def _run(command: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=check, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _submitted_job_count(user: str) -> tuple[int, list[str]]:
    result = _run(["squeue", "-u", user, "-h", "-o", "%i|%j|%T"])
    ids = parse_job_ids(result.stdout)
    return len(ids), ids


def _write_pause(correction_root: Path, *, name: str, payload: dict) -> None:
    atomic_write_json(correction_root / "failure_control" / f"{name}.json", payload)


def _submit_successor(
    *, store: ChainStateStore, correction_root: Path, sbatch_path: Path,
    current_job_id: str, current_index: int, next_index: int,
) -> str | None:
    user = os.environ.get("USER", "xiaopli2")
    manual = resume_command(sbatch_path=sbatch_path, next_index=next_index)
    with store.locked() as state:
        if state.get("successor_index") == next_index and state.get("successor_submission_status") == "SUBMITTED":
            return str(state.get("successor_job_id"))
        if state.get("successor_index") == next_index:
            existing_status = state.get("successor_submission_status")
            if existing_status == "INTENT_PERSISTED":
                if state.get("successor_submission_owner_job_id") != current_job_id:
                    state["successor_submission_status"] = "SUBMISSION_UNCERTAIN"
                    state["successor_manual_resume_command"] = manual
                    return None
                reserved = True
            else:
                reserved = False
            if existing_status == "SUBMITTING":
                state["successor_submission_status"] = "SUBMISSION_UNCERTAIN"
                state["successor_manual_resume_command"] = manual
                _write_pause(correction_root, name="CHAIN_SUCCESSOR_SUBMISSION_UNCERTAIN", payload={
                    "schema_version": 1, "status": "CHAIN_SUCCESSOR_SUBMISSION_UNCERTAIN",
                    "timestamp_utc": utc_now(), "current_index": current_index,
                    "successor_index": next_index, "manual_resume_command": manual,
                    "automatic_resubmission_allowed": False, "global_stop_activated": False,
                })
                return None
            if existing_status in {"SUBMISSION_UNCERTAIN", "PAUSED_SUBMIT_LIMIT", "FAILED_AFTER_RETRIES"}:
                return None
        else:
            reserved = False
        if not reserved:
            reserved = reserve_successor(state, current_index=current_index, next_index=next_index)
            if not reserved:
                return None
            state["successor_submission_owner_job_id"] = current_job_id
    try:
        count, job_ids = _submitted_job_count(user)
    except Exception as exc:
        with store.locked() as state:
            state["successor_submission_status"] = "SUBMISSION_UNCERTAIN"
            state["successor_submission_error"] = f"job-count check failed: {type(exc).__name__}: {exc}"
            state["successor_manual_resume_command"] = manual
        _write_pause(correction_root, name="CHAIN_SUCCESSOR_SUBMISSION_UNCERTAIN", payload={
            "schema_version": 1, "status": "CHAIN_SUCCESSOR_SUBMISSION_UNCERTAIN",
            "timestamp_utc": utc_now(), "current_index": current_index,
            "successor_index": next_index, "error": f"{type(exc).__name__}: {exc}",
            "manual_resume_command": manual, "automatic_resubmission_allowed": False,
            "global_stop_activated": False,
        })
        return None
    if count >= 4:
        with store.locked() as state:
            state["successor_submission_status"] = "PAUSED_SUBMIT_LIMIT"
            state["successor_manual_resume_command"] = manual
        payload = {
            "schema_version": 1, "status": "CHAIN_PAUSED_SUBMIT_LIMIT", "timestamp_utc": utc_now(),
            "current_index": current_index, "successor_index": next_index,
            "current_user_submitted_job_count": count, "observed_job_ids": job_ids,
            "manual_resume_command": manual, "global_stop_activated": False,
        }
        _write_pause(correction_root, name="CHAIN_PAUSED_SUBMIT_LIMIT", payload=payload)
        store.record_job_event(payload)
        return None
    with store.locked() as state:
        if state.get("successor_submission_status") != "INTENT_PERSISTED":
            return None
        state["successor_submission_status"] = "SUBMITTING"
        state["successor_attempt_count"] = 0
    command = successor_command(
        sbatch_path=sbatch_path, current_job_id=current_job_id, next_index=next_index,
    )
    result = None
    for attempt, delay in enumerate((0, 5, 15), start=1):
        if delay:
            time.sleep(delay)
        result = _run(command, check=False)
        with store.locked() as state:
            state["successor_attempt_count"] = attempt
        if result.returncode == 0:
            break
        if "AssocMaxSubmitJobLimit" not in (result.stderr + result.stdout):
            break
    if result is not None and result.returncode == 0:
        successor_job_id = result.stdout.strip().split(";", 1)[0]
        if not successor_job_id.isdigit():
            with store.locked() as state:
                state["successor_submission_status"] = "SUBMISSION_UNCERTAIN"
                state["successor_submission_error"] = f"sbatch returned an unrecognized job ID: {result.stdout!r}"
                state["successor_manual_resume_command"] = manual
            _write_pause(correction_root, name="CHAIN_SUCCESSOR_SUBMISSION_UNCERTAIN", payload={
                "schema_version": 1, "status": "CHAIN_SUCCESSOR_SUBMISSION_UNCERTAIN",
                "timestamp_utc": utc_now(), "current_index": current_index,
                "successor_index": next_index, "error": f"unrecognized sbatch output: {result.stdout!r}",
                "manual_resume_command": manual, "automatic_resubmission_allowed": False,
                "global_stop_activated": False,
            })
            return None
        with store.locked() as state:
            state["successor_submission_status"] = "INTENT_PERSISTED"
            complete_successor_submission(state, next_index=next_index, job_id=successor_job_id)
        store.record_job_event({
            "event": "SUCCESSOR_SUBMITTED", "current_index": current_index,
            "successor_index": next_index, "successor_job_id": successor_job_id,
            "parent_job_id": current_job_id, "command": command,
        })
        return successor_job_id
    error = "no sbatch result" if result is None else (result.stderr or result.stdout).strip()
    with store.locked() as state:
        state["successor_submission_status"] = "FAILED_AFTER_RETRIES"
        state["successor_submission_error"] = error
        state["successor_manual_resume_command"] = manual
    payload = {
        "schema_version": 1, "status": "CHAIN_SUCCESSOR_SUBMISSION_FAILED",
        "timestamp_utc": utc_now(), "current_index": current_index, "successor_index": next_index,
        "attempt_count": 3 if "AssocMaxSubmitJobLimit" in error else 1,
        "error": error, "manual_resume_command": manual, "global_stop_activated": False,
    }
    _write_pause(correction_root, name="CHAIN_SUCCESSOR_SUBMISSION_FAILED", payload=payload)
    store.record_job_event(payload)
    return None


def _run_one_shard(full_data_root: Path, index: int) -> None:
    command = [
        sys.executable, "-m", "scripts.run_stage_b4_full_data_array",
        "--output-root", str(full_data_root), "--array-index", str(index),
        "--workers", "2", "--resume", "--heartbeat-seconds", "30", "--shared-prefill", "off",
    ]
    subprocess.run(command, check=True)


def _main(args) -> int:
    full_data_root = Path(args.full_data_root).resolve()
    correction_root = Path(args.correction_root).resolve()
    index = validate_chain_index(args.chain_index)
    seal_report = verify_chain_seal(correction_root)
    verify_submission_seal(full_data_root)
    plan_path = full_data_root / "manifests/calibrated_shard_plan.jsonl"
    if sha256_file(plan_path) != SHARD_PLAN_SHA256:
        raise ChainContractError("frozen shard plan SHA-256 changed")
    mapping = load_chain_mapping(correction_root / "runtime_contract/chain_index_to_shard_id.json")
    original_mapping = load_chain_mapping(full_data_root / "submission/array_index_to_shard_id.json")
    if mapping != original_mapping:
        raise ChainContractError("chain mapping differs from the frozen array-index mapping")
    shard_id = mapping[index]
    stop_path = full_data_root / "control/GLOBAL_STOP.json"
    check_global_stop(stop_path, checkpoint=f"chain_{index}_before_model_load")
    if args.dry_run:
        print(json.dumps({
            "status": "PASS", "chain_index": index, "shard_id": shard_id,
            "seal": seal_report, "model_loaded": False, "sbatch_called": False,
        }, sort_keys=True))
        return 0
    current_job_id = os.environ.get("SLURM_JOB_ID")
    if not current_job_id or not current_job_id.isdigit():
        raise ChainContractError("production chain execution requires numeric SLURM_JOB_ID")
    parent_job_id = os.environ.get("CHAIN_PARENT_JOB_ID")
    store = ChainStateStore(correction_root / "control")
    store.record_job_event({
        "event": "CHAIN_JOB_STARTED", "chain_index": index, "shard_id": shard_id,
        "job_id": current_job_id, "parent_job_id": parent_job_id,
    })
    pre_report = validate_shard(full_data_root, shard_id)
    if pre_report["status"] != "PASS":
        _run_one_shard(full_data_root, index)
    report = validate_shard(full_data_root, shard_id)
    report_path = correction_root / "reports" / "shard_validation" / f"shard_{shard_id:03d}.json"
    atomic_write_json(report_path, report)
    if report["status"] != "PASS":
        write_global_stop(
            stop_path, reason="worker_durability_failure",
            detail=f"shard validator failed: shard={shard_id} report={report_path}",
            shard_id=shard_id, slurm_job_id=current_job_id,
        )
        with store.locked() as state:
            state["current_status"] = "SHARD_VALIDATION_FAILED"
            state["current_shard_validation_status"] = report["status"]
            state["failed_shard_index"] = index
        raise ChainContractError(f"shard-level validator did not pass: {report_path}")
    with store.locked() as state:
        if state.get("submission_seal_sha256") != seal_report["chain_submission_seal_sha256"]:
            raise ChainContractError("mutable chain state is bound to a different submission seal")
        mark_shard_pass(
            state, index=index, shard_id=shard_id, job_id=current_job_id,
            parent_job_id=parent_job_id,
        )
    store.record_job_event({
        "event": "SHARD_VALIDATED_PASS", "chain_index": index, "shard_id": shard_id,
        "job_id": current_job_id, "report_path": str(report_path),
    })
    if index == CHAIN_INDEX_END:
        complete = {
            "schema_version": 1, "status": "CHAIN_COMPLETE", "timestamp_utc": utc_now(),
            "final_index": index, "final_shard_id": shard_id, "final_job_id": current_job_id,
            "successor_submitted": False,
        }
        atomic_write_json(correction_root / "control/CHAIN_COMPLETE.json", complete)
        with store.locked() as state:
            state["current_status"] = "CHAIN_COMPLETE"
            state["successor_submission_status"] = "NOT_APPLICABLE_FINAL_INDEX"
        return 0
    sbatch_path = correction_root / "submission/submit_full_data_chain.sbatch"
    _submit_successor(
        store=store, correction_root=correction_root, sbatch_path=sbatch_path,
        current_job_id=current_job_id, current_index=index, next_index=index + 1,
    )
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        return _main(args)
    except GlobalStopActive:
        raise
    except Exception as exc:
        detail = f"{type(exc).__name__}: {exc}"
        lowered = detail.lower()
        if "parser execution" in lowered:
            reason = "parser_execution_error"
        elif "streamingllm" in lowered:
            reason = "streamingllm_invariant_violation"
        elif "h2o" in lowered and "prefill" in lowered:
            reason = "h2o_wrong_prefill_mode"
        elif "h2o" in lowered:
            reason = "h2o_invariant_violation"
        elif "strict-full" in lowered:
            reason = "strict_full_reference_violation"
        elif "duplicate" in lowered or "missing execution" in lowered:
            reason = "missing_or_duplicate_execution_key"
        elif "out of memory" in lowered or "oom" in lowered:
            reason = "oom"
        elif "corrupt" in lowered or "truncated" in lowered:
            reason = "corrupt_record"
        elif "seal" in lowered or "hash" in lowered or "contract" in lowered:
            reason = "runtime_source_seal_mismatch"
        else:
            reason = "worker_durability_failure"
        try:
            index = validate_chain_index(args.chain_index)
        except Exception:
            index = None
        write_global_stop(
            Path(args.full_data_root).resolve() / "control/GLOBAL_STOP.json",
            reason=reason, detail=detail, shard_id=index,
            slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        )
        raise


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except GlobalStopActive as exc:
        print(str(exc), flush=True)
        raise SystemExit(42)
    except Exception as exc:
        print(f"STAGE_B4_CHAIN_FAILED error_type={type(exc).__name__} error={exc}", flush=True)
        raise

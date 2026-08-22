"""Atomic global stop-sentinel support for the Stage B.4 Slurm array."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Mapping


STOP_TRIGGERS = (
    "runtime_source_seal_mismatch",
    "prompt_token_config_gold_mismatch",
    "missing_or_duplicate_execution_key",
    "strict_full_reference_violation",
    "fallback",
    "parser_execution_error",
    "streamingllm_invariant_violation",
    "h2o_invariant_violation",
    "h2o_wrong_prefill_mode",
    "oom",
    "corrupt_record",
    "worker_durability_failure",
    "unrecoverable_filesystem_error",
)

NON_TRIGGERS = (
    "parsed_but_invalid_prediction",
    "metric_decrease",
    "compressed_prediction_differs_from_strict_full",
    "model_output_quality_variation",
)


class GlobalStopActive(RuntimeError):
    """Raised before model loading when the global sentinel exists."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_stop(path: Path) -> dict | None:
    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise GlobalStopActive(f"invalid global stop sentinel: {path}")
    return value


def check_global_stop(path: Path, *, checkpoint: str) -> None:
    payload = read_stop(path)
    if payload is not None:
        reason = payload.get("reason", "unspecified")
        raise GlobalStopActive(
            f"STOPPED_BY_GLOBAL_SENTINEL checkpoint={checkpoint} reason={reason} path={path}"
        )


def write_global_stop(
    path: Path,
    *,
    reason: str,
    detail: str,
    shard_id: int | None,
    worker_id: int | None = None,
    slurm_job_id: str | None = None,
) -> dict:
    """Create the sentinel once without replacing the first failure evidence."""
    if reason not in STOP_TRIGGERS:
        raise ValueError(f"reason is not an infrastructure/protocol stop trigger: {reason}")
    payload = {
        "schema_version": 1,
        "status": "GLOBAL_STOP_ACTIVE",
        "created_at_utc": utc_now(),
        "reason": reason,
        "detail": detail,
        "shard_id": shard_id,
        "worker_id": worker_id,
        "slurm_job_id": slurm_job_id or os.environ.get("SLURM_JOB_ID"),
        "automatic_clear_allowed": False,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    except FileExistsError:
        existing = read_stop(path)
        return existing or payload
    try:
        os.write(descriptor, data)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    return payload


def contract() -> dict:
    return {
        "schema_version": 1,
        "sentinel_relative_path": "control/GLOBAL_STOP.json",
        "atomic_first_writer_wins": True,
        "automatic_clear_allowed": False,
        "checkpoints": ["before_model_load", "before_worker_start", "before_logical_unit_loop_iteration"],
        "stop_triggers": list(STOP_TRIGGERS),
        "non_triggers": list(NON_TRIGGERS),
        "stopped_status": "STOPPED_BY_GLOBAL_SENTINEL",
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-path", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args(argv)
    try:
        check_global_stop(Path(args.control_path), checkpoint=args.checkpoint)
    except GlobalStopActive as exc:
        print(str(exc), flush=True)
        return 42
    print(f"GLOBAL_STOP_CHECK=PASS checkpoint={args.checkpoint}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


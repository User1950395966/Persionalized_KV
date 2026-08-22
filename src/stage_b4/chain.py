"""State, seal, and submission primitives for sequential Stage B.4 jobs."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
from typing import Iterator, Mapping, Sequence


CHAIN_INDEX_START = 0
CHAIN_INDEX_END = 56
CHAIN_INDEX_COUNT = 57
SHARD_PLAN_SHA256 = "912c35112d8b84775412247b1577e00935c6dbe9441e13eaa84b3ab5f2bf7f30"
ORIGINAL_SUBMISSION_SEAL_SHA256 = "655dd8996c675dc0d7502150afc353da92deed6d636dca0e67a8b9394517211d"
CORRECTED_VALIDATOR_SHA256 = "5b371d89c9b5f81e15b8cfd2b35259d225d38dd93ecd09bf4736811d201ea1d9"


class ChainContractError(RuntimeError):
    """Raised when orchestration cannot preserve the frozen contract."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    data = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def append_jsonl_durable(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ChainContractError(f"expected JSON object: {path}")
    return value


def validate_chain_index(value: object) -> int:
    if isinstance(value, bool):
        raise ChainContractError(f"CHAIN_INDEX must be an integer: {value!r}")
    try:
        index = int(str(value))
    except (TypeError, ValueError) as exc:
        raise ChainContractError(f"CHAIN_INDEX must be an integer: {value!r}") from exc
    if str(index) != str(value).strip() or not CHAIN_INDEX_START <= index <= CHAIN_INDEX_END:
        raise ChainContractError(f"CHAIN_INDEX must be in 0..56: {value!r}")
    return index


def load_chain_mapping(path: Path) -> dict[int, int]:
    payload = read_json(path)
    raw = payload.get("mapping")
    if not isinstance(raw, dict):
        raise ChainContractError("chain mapping is missing")
    mapping = {validate_chain_index(key): value for key, value in raw.items()}
    if set(mapping) != set(range(CHAIN_INDEX_COUNT)):
        raise ChainContractError("chain mapping does not cover exactly 0..56")
    if any(type(value) is not int for value in mapping.values()):
        raise ChainContractError("chain mapping contains a non-integer shard ID")
    if set(mapping.values()) != set(range(CHAIN_INDEX_COUNT)):
        raise ChainContractError("chain mapping is not a one-to-one mapping to shards 0..56")
    return mapping


def verify_chain_seal(correction_root: Path) -> dict:
    seal_path = correction_root / "seals/chain_submission_seal.json"
    detached_path = correction_root / "seals/chain_submission_seal_sha256.txt"
    if not seal_path.is_file() or not detached_path.is_file():
        raise ChainContractError("chain submission seal is missing")
    expected = detached_path.read_text(encoding="utf-8").split()[0]
    actual = sha256_file(seal_path)
    if actual != expected:
        raise ChainContractError(f"chain seal identity mismatch: expected={expected} actual={actual}")
    seal = read_json(seal_path)
    if seal.get("shard_plan_sha256") != SHARD_PLAN_SHA256:
        raise ChainContractError("chain seal has the wrong shard-plan identity")
    if seal.get("original_submission_seal_sha256") != ORIGINAL_SUBMISSION_SEAL_SHA256:
        raise ChainContractError("chain seal has the wrong parent submission identity")
    if seal.get("chain_index_range") != "0-56" or seal.get("shards_per_job") != 1:
        raise ChainContractError("chain index or shards-per-job contract mismatch")
    mismatches = []
    for entry in seal.get("files", []):
        path = Path(str(entry.get("path", "")))
        file_sha = sha256_file(path) if path.is_file() else None
        if file_sha != entry.get("sha256"):
            mismatches.append({"path": str(path), "expected": entry.get("sha256"), "actual": file_sha})
    if mismatches:
        raise ChainContractError(f"chain sealed files changed: {mismatches[:5]}")
    return {"status": "PASS", "chain_submission_seal_sha256": actual, "verified_file_count": len(seal.get("files", []))}


def initial_state(*, chain_id: str, seal_sha256: str, shard_plan_sha256: str) -> dict:
    return {
        "schema_version": 1,
        "chain_id": chain_id,
        "submission_seal_sha256": seal_sha256,
        "shard_plan_sha256": shard_plan_sha256,
        "current_index": None,
        "current_shard_id": None,
        "current_job_id": None,
        "parent_job_id": None,
        "current_status": "PREPARED_NOT_SUBMITTED",
        "current_shard_validation_status": None,
        "successor_index": None,
        "successor_job_id": None,
        "successor_submission_status": "NOT_ATTEMPTED",
        "completed_shard_indices": [],
        "failed_shard_index": None,
        "updated_at": utc_now(),
    }


class ChainStateStore:
    def __init__(self, control_root: Path):
        self.control_root = control_root
        self.state_path = control_root / "chain_state.json"
        self.jobs_path = control_root / "chain_jobs.jsonl"
        self.lock_path = control_root / "chain_lock"

    @contextmanager
    def locked(self) -> Iterator[dict]:
        self.control_root.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as lock_handle:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            if not self.state_path.is_file():
                raise ChainContractError(f"chain state is missing: {self.state_path}")
            state = read_json(self.state_path)
            yield state
            state["updated_at"] = utc_now()
            atomic_write_json(self.state_path, state)
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)

    def record_job_event(self, payload: Mapping[str, object]) -> None:
        append_jsonl_durable(self.jobs_path, {"timestamp_utc": utc_now(), **payload})


def mark_shard_pass(state: dict, *, index: int, shard_id: int, job_id: str, parent_job_id: str | None) -> None:
    completed = {int(value) for value in state.get("completed_shard_indices", [])}
    completed.add(index)
    state.update({
        "current_index": index,
        "current_shard_id": shard_id,
        "current_job_id": job_id,
        "parent_job_id": parent_job_id,
        "current_status": "SHARD_VALIDATED_PASS",
        "current_shard_validation_status": "PASS",
        "completed_shard_indices": sorted(completed),
        "failed_shard_index": None,
    })


def reserve_successor(state: dict, *, current_index: int, next_index: int) -> bool:
    if state.get("successor_index") == next_index:
        status = state.get("successor_submission_status")
        if status in {"INTENT_PERSISTED", "SUBMITTED", "PAUSED_SUBMIT_LIMIT", "SUBMISSION_UNCERTAIN"}:
            return False
    state.update({
        "successor_index": next_index,
        "successor_job_id": None,
        "successor_submission_status": "INTENT_PERSISTED",
        "successor_parent_index": current_index,
    })
    return True


def complete_successor_submission(state: dict, *, next_index: int, job_id: str) -> None:
    if state.get("successor_index") != next_index or state.get("successor_submission_status") != "INTENT_PERSISTED":
        raise ChainContractError("successor was not reserved before persistence")
    state["successor_job_id"] = job_id
    state["successor_submission_status"] = "SUBMITTED"


def parse_job_ids(text: str) -> list[str]:
    values = []
    for line in text.splitlines():
        token = line.strip().split("|", 1)[0].strip()
        if token:
            values.append(token)
    return values


def successor_command(*, sbatch_path: Path, current_job_id: str, next_index: int) -> list[str]:
    return [
        "sbatch", "--parsable", f"--dependency=afterok:{current_job_id}",
        f"--job-name=stage_b4_chain_{next_index:02d}",
        f"--export=ALL,CHAIN_INDEX={next_index},CHAIN_PARENT_JOB_ID={current_job_id}",
        str(sbatch_path.resolve()),
    ]


def resume_command(*, sbatch_path: Path, next_index: int, parent_job_id: str | None = None) -> str:
    exported = f"ALL,CHAIN_INDEX={next_index}"
    dependency = ""
    if parent_job_id:
        exported += f",CHAIN_PARENT_JOB_ID={parent_job_id}"
        dependency = f" --dependency=afterok:{parent_job_id}"
    return f"sbatch{dependency} --export={exported} {sbatch_path.resolve()}"


def audit_mapping(mapping: Mapping[int, int], plan_rows: Sequence[Mapping[str, object]]) -> dict:
    shard_ids = [int(row["shard_index"]) for row in plan_rows]
    logical_ids = [str(row["logical_unit_id"]) for row in plan_rows]
    worker_errors = sum(type(row.get("worker_id")) is not int or int(row["worker_id"]) not in (0, 1) for row in plan_rows)
    unknown_shards = set(shard_ids) - set(mapping.values())
    return {
        "status": "PASS" if (
            len(mapping) == 57 and set(mapping) == set(range(57)) and set(mapping.values()) == set(range(57))
            and len(plan_rows) == 40208 and len(set(logical_ids)) == 40208 and not unknown_shards and worker_errors == 0
        ) else "FAIL",
        "chain_index_count": len(mapping),
        "chain_index_range": "0..56",
        "missing_chain_indices": len(set(range(57)) - set(mapping)),
        "duplicate_chain_indices": len(mapping) - len(set(mapping)),
        "mapped_shard_count": len(set(mapping.values())),
        "logical_unit_count": len(plan_rows),
        "unique_logical_unit_count": len(set(logical_ids)),
        "unknown_shard_count": len(unknown_shards),
        "worker_partition_errors": worker_errors,
        "shard_plan_changed": False,
    }


__all__ = [
    "CHAIN_INDEX_COUNT", "CHAIN_INDEX_END", "CHAIN_INDEX_START", "CORRECTED_VALIDATOR_SHA256",
    "ChainContractError", "ChainStateStore", "ORIGINAL_SUBMISSION_SEAL_SHA256", "SHARD_PLAN_SHA256",
    "append_jsonl_durable", "atomic_write_json", "audit_mapping", "complete_successor_submission",
    "initial_state", "load_chain_mapping", "mark_shard_pass", "parse_job_ids", "read_json",
    "reserve_successor", "resume_command", "sha256_file", "successor_command", "utc_now",
    "validate_chain_index", "verify_chain_seal",
]

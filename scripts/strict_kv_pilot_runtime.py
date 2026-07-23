"""Crash-safe persistence and telemetry primitives for the strict-KV pilot.

This module deliberately has no model or KV-policy dependencies.  Workers own
their JSONL files, so two context workers never concurrently append to one
file.  A coordinator atomically rebuilds canonical artifacts from validated
worker files.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import threading
import time
from typing import Callable, Iterable, Mapping, Sequence


class PilotRuntimeError(RuntimeError):
    """Base error for durable pilot runtime guards."""


class DuplicateRecordError(PilotRuntimeError):
    """Raised when a canonical key appears more than once."""


class ConflictingDuplicateRecord(PilotRuntimeError):
    """Raised when duplicated canonical keys carry different records."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def _fsync_directory(path: Path) -> None:
    """Persist a replacement directory entry where the platform permits it."""
    try:
        descriptor = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_write_text(path: Path, text: str) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    _fsync_directory(path.parent)
    return time.perf_counter() - started


def atomic_write_json(path: Path, value: Mapping[str, object]) -> float:
    return atomic_write_text(path, json.dumps(dict(value), ensure_ascii=False, indent=2) + "\n")


def atomic_write_jsonl(path: Path, rows: Iterable[Mapping[str, object]]) -> float:
    return atomic_write_text(
        path,
        "".join(json.dumps(dict(row), ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows),
    )


def append_jsonl_durable(path: Path, row: Mapping[str, object]) -> dict:
    """Commit one JSONL record before reporting it as completed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialization_started = time.perf_counter()
    line = json.dumps(dict(row), ensure_ascii=False, separators=(",", ":")) + "\n"
    serialization_seconds = time.perf_counter() - serialization_started
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        fsync_started = time.perf_counter()
        os.fsync(handle.fileno())
        fsync_seconds = time.perf_counter() - fsync_started
    return {
        "serialization_seconds": serialization_seconds,
        "fsync_seconds": fsync_seconds,
        "bytes_written": len(line.encode("utf-8")),
    }


def canonical_record_key(row: Mapping[str, object]) -> tuple[str, str, str, str, object, str, str]:
    required = ("task", "prompt_method", "sample_key", "policy", "generation_config_hash", "prompt_sha256")
    missing = [name for name in required if row.get(name) in (None, "")]
    if missing:
        raise PilotRuntimeError("record is missing canonical key fields: " + ", ".join(missing))
    policy = str(row["policy"])
    budget = row.get("budget")
    if policy == "full_kv_strict_backend":
        if budget not in (None, "full"):
            raise PilotRuntimeError("strict-full canonical record must use budget=full")
        canonical_budget: object = "full"
    else:
        if budget in (None, "full"):
            raise PilotRuntimeError("compressed canonical record requires a numeric budget")
        canonical_budget = int(budget)
    return (
        str(row["task"]),
        str(row["prompt_method"]),
        str(row["sample_key"]),
        policy,
        canonical_budget,
        str(row["generation_config_hash"]),
        str(row["prompt_sha256"]),
    )


def canonical_key_text(row: Mapping[str, object]) -> str:
    return canonical_json(canonical_record_key(row))


def scan_jsonl(path: Path, *, allow_incomplete_tail: bool) -> tuple[list[dict], dict | None]:
    """Read committed rows and optionally identify one interrupted final line."""
    if not path.exists():
        return [], None
    raw_lines = path.read_bytes().splitlines(keepends=True)
    rows: list[dict] = []
    for index, raw in enumerate(raw_lines):
        is_final = index == len(raw_lines) - 1
        committed = raw.endswith(b"\n")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            if allow_incomplete_tail and is_final:
                return rows, {"path": str(path), "line_index": index, "reason": "invalid_utf8_tail", "raw_sha256": hashlib.sha256(raw).hexdigest()}
            raise PilotRuntimeError(f"invalid UTF-8 in JSONL {path} line {index + 1}") from exc
        if not text.strip():
            continue
        if is_final and not committed:
            if allow_incomplete_tail:
                return rows, {"path": str(path), "line_index": index, "reason": "unterminated_tail", "raw_sha256": hashlib.sha256(raw).hexdigest()}
            raise PilotRuntimeError(f"unterminated JSONL tail in {path}")
        try:
            decoded = json.loads(text)
        except json.JSONDecodeError as exc:
            if allow_incomplete_tail and is_final:
                return rows, {"path": str(path), "line_index": index, "reason": "invalid_json_tail", "raw_sha256": hashlib.sha256(raw).hexdigest()}
            raise PilotRuntimeError(f"invalid JSONL record in {path} line {index + 1}") from exc
        if not isinstance(decoded, dict):
            raise PilotRuntimeError(f"non-object JSONL record in {path} line {index + 1}")
        rows.append(decoded)
    return rows, None


def recover_incomplete_tail(path: Path, recovery_dir: Path) -> dict | None:
    """Back up and remove one incomplete final line before an explicit resume."""
    rows, partial = scan_jsonl(path, allow_incomplete_tail=True)
    if partial is None:
        return None
    recovery_dir.mkdir(parents=True, exist_ok=True)
    backup = recovery_dir / (path.name + ".before_tail_recovery")
    if not backup.exists():
        shutil.copy2(path, backup)
    atomic_write_jsonl(path, rows)
    report = {
        "timestamp_utc": utc_now(),
        "source_path": str(path),
        "backup_path": str(backup),
        "valid_record_count": len(rows),
        "discarded_tail": partial,
    }
    atomic_write_json(recovery_dir / (path.name + ".tail_recovery.json"), report)
    return report


def load_unique_records(paths: Sequence[Path], *, recovery_dir: Path | None = None) -> tuple[dict[tuple, dict], list[dict]]:
    """Load only valid committed records and fail on any duplicate key."""
    records: dict[tuple, dict] = {}
    recoveries: list[dict] = []
    for path in paths:
        if recovery_dir is not None:
            recovered = recover_incomplete_tail(path, recovery_dir)
            if recovered is not None:
                recoveries.append(recovered)
        rows, partial = scan_jsonl(path, allow_incomplete_tail=False)
        if partial is not None:
            raise PilotRuntimeError(f"unrecovered partial JSONL tail: {path}")
        for row in rows:
            key = canonical_record_key(row)
            previous = records.get(key)
            if previous is None:
                records[key] = row
                continue
            if canonical_json(previous) != canonical_json(row):
                raise ConflictingDuplicateRecord(f"CONFLICTING_DUPLICATE_RECORD: {canonical_json(key)}")
            raise DuplicateRecordError(f"DUPLICATE_RECORD: {canonical_json(key)}")
    return records, recoveries


def partition_contexts(contexts: Sequence[Mapping[str, object]], worker_count: int) -> list[list[dict]]:
    if worker_count < 1:
        raise PilotRuntimeError("worker_count must be positive")
    assignments: list[list[dict]] = [[] for _ in range(worker_count)]
    seen: set[tuple[str, str, str]] = set()
    for context in sorted(contexts, key=lambda row: int(row["selection_order"])):
        identity = (str(context["task"]), str(context["prompt_method"]), str(context["sample_key"]))
        if identity in seen:
            raise PilotRuntimeError(f"duplicate context in worker partition: {identity}")
        seen.add(identity)
        worker_id = int(context["selection_order"]) % worker_count
        assignments[worker_id].append(dict(context))
    if sum(len(rows) for rows in assignments) != len(contexts):
        raise PilotRuntimeError("worker partition lost contexts")
    return assignments


class HeartbeatWriter:
    """Atomically publish worker state without blocking model execution."""

    def __init__(
        self,
        path: Path,
        initial: Mapping[str, object],
        *,
        interval_seconds: float = 30.0,
        memory_provider: Callable[[], Mapping[str, object]] | None = None,
    ) -> None:
        self.path = path
        self.interval_seconds = float(interval_seconds)
        self.memory_provider = memory_provider
        self._state = dict(initial)
        self._state.setdefault("hostname", socket.gethostname())
        self._state.setdefault("pid", os.getpid())
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="strict-kv-heartbeat", daemon=True)

    def update(self, **values: object) -> None:
        with self._lock:
            self._state.update(values)

    def snapshot(self) -> dict:
        with self._lock:
            payload = dict(self._state)
        payload["timestamp_utc"] = utc_now()
        if self.memory_provider is not None:
            try:
                payload["cuda_memory"] = dict(self.memory_provider())
            except Exception as exc:  # Telemetry must never terminate inference.
                payload["cuda_memory_warning"] = f"{type(exc).__name__}: {exc}"
        return payload

    def write_now(self) -> None:
        with self._write_lock:
            atomic_write_json(self.path, self.snapshot())

    def start(self) -> None:
        self.write_now()
        self._thread.start()

    def finish(self, status: str, **values: object) -> None:
        self.update(status=status, **values)
        self.write_now()
        self._stop.set()
        self._thread.join(timeout=max(1.0, self.interval_seconds + 1.0))

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            try:
                self.write_now()
            except Exception:
                # The next interval may succeed; a telemetry failure is recorded
                # by the coordinator without changing generation semantics.
                pass

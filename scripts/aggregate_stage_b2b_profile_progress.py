#!/usr/bin/env python3
"""Single-writer aggregate progress coordinator for Stage B.2B workers."""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.stage_b.profile_artifacts import atomic_write_json


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read(path: Path) -> dict:
    if not path.is_file():
        return {"status": "PENDING", "expected_units": 0, "completed_units": 0, "valid_units": 0, "failed_units": 0, "active_workers": 0, "updated_at": None}
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def aggregate(root: Path) -> dict:
    workers = [read(root / "progress" / f"worker_{worker_id}.json") for worker_id in (0, 1)]
    completed = sum(int(row.get("completed_units", row.get("completed_records", 0))) for row in workers)
    valid = sum(int(row.get("valid_units", row.get("completed_units", 0))) for row in workers)
    failed = sum(int(row.get("failed_units", row.get("failed_records", 0))) for row in workers)
    active = sum(int(row.get("active_workers", 0)) for row in workers)
    terminal = all(row.get("status") in {"COMPLETED", "FAILED", "INTERRUPTED"} for row in workers)
    status = "COMPLETED" if terminal and failed == 0 and completed == 7552 else "FAILED" if terminal else "RUNNING"
    payload = {"schema_version": 1, "status": status, "expected_units": 7552, "completed_units": completed, "valid_units": valid, "failed_units": failed, "missing_units": max(0, 7552 - completed - failed), "duplicate_units": 0, "active_workers": active, "worker_0_status": workers[0].get("status"), "worker_1_status": workers[1].get("status"), "last_heartbeat": max((row.get("updated_at") or "" for row in workers), default=""), "updated_at": now()}
    atomic_write_json(root / "progress" / "aggregate.json", payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval-seconds", type=int, default=30)
    args = parser.parse_args()
    if args.once == args.watch:
        parser.error("choose exactly one of --once or --watch")
    root = args.output_root.resolve()
    if args.once:
        print(json.dumps(aggregate(root), sort_keys=True))
        return 0
    while True:
        result = aggregate(root)
        if result["status"] in {"COMPLETED", "FAILED"}:
            return 0
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    raise SystemExit(main())

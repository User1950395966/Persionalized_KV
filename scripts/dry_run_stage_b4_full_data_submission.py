#!/usr/bin/env python3
"""CPU-only full-package dry run for the Stage B.4 array."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

from src.stage_b4.global_stop import GlobalStopActive, check_global_stop, write_global_stop
from src.stage_b4.prelaunch import verify_submission_seal
from src.stage_b4.runtime_contract import plan_resume, read_json, read_jsonl, validate_runtime_matrix, verify_runtime_manifest_seal


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args(argv)
    root = Path(args.output_root).resolve()
    seal = verify_submission_seal(root)
    mapping = read_json(root / "submission/array_index_to_shard_id.json")["mapping"]
    if mapping != {str(index): index for index in range(57)}:
        raise RuntimeError("array mapping is not exactly 0 through 56")
    logical_ids = set()
    execution_keys = set()
    worker_counts = Counter()
    partial_resume_pass = already_complete_pass = True
    for array_index in range(57):
        shard_id = int(mapping[str(array_index)])
        shard = root / "shards" / f"shard_{shard_id:03d}"
        verify_runtime_manifest_seal(shard)
        logical = read_jsonl(shard / "runtime_contract/runtime_logical_unit_manifest.jsonl")
        conditions = read_jsonl(shard / "runtime_contract/runtime_condition_manifest.jsonl")
        validate_runtime_matrix(logical, conditions, expected_logical_count=len(logical))
        ids = {row["logical_unit_id"] for row in logical}
        if ids & logical_ids:
            raise RuntimeError(f"cross-shard logical-unit overlap at shard {shard_id}")
        logical_ids |= ids
        keys = {row["execution_key"] for row in conditions}
        if keys & execution_keys:
            raise RuntimeError(f"cross-shard execution-key overlap at shard {shard_id}")
        execution_keys |= keys
        for row in logical:
            worker_counts[(shard_id, int(row["worker_id"]))] += 1
        first = conditions[0]
        completed = [{
            "execution_key": first["execution_key"], "logical_unit_id": first["logical_unit_id"],
            "policy_name": first["policy_name"], "runtime_contract_id": first["runtime_contract_id"],
            "strict_full_reference_key": first["strict_full_reference_key"], "completion_status": "completed_success",
        }]
        partial_resume_pass &= plan_resume(conditions, completed)["completed_execution_keys"] == 1
        all_completed = [{
            "execution_key": row["execution_key"], "logical_unit_id": row["logical_unit_id"],
            "policy_name": row["policy_name"], "runtime_contract_id": row["runtime_contract_id"],
            "strict_full_reference_key": row["strict_full_reference_key"], "completion_status": "completed_success",
        } for row in conditions]
        already_complete_pass &= len(plan_resume(conditions, all_completed)["pending_execution_keys"]) == 0
    if len(logical_ids) != 40208 or len(execution_keys) != 120624:
        raise RuntimeError("full dry-run universe/execution closure failed")
    if any(worker_counts[(shard_id, worker)] == 0 for shard_id in range(57) for worker in (0, 1)):
        raise RuntimeError("one or more shard workers have no ownership")
    with tempfile.TemporaryDirectory() as directory:
        stop_path = Path(directory) / "GLOBAL_STOP.json"
        check_global_stop(stop_path, checkpoint="simulated_first_start")
        write_global_stop(stop_path, reason="corrupt_record", detail="synthetic", shard_id=0)
        sentinel_blocked = False
        try:
            check_global_stop(stop_path, checkpoint="simulated_later_array_element")
        except GlobalStopActive:
            sentinel_blocked = True
    report = {
        "status": "PASS" if partial_resume_pass and already_complete_pass and sentinel_blocked else "FAIL",
        "models_loaded": False, "slurm_called": False,
        "array_indices_simulated": 57, "logical_units_parsed": len(logical_ids),
        "execution_keys_parsed": len(execution_keys), "workers_per_shard_simulated": 2,
        "first_start_simulation": "PASS", "partial_resume_simulation": "PASS" if partial_resume_pass else "FAIL",
        "already_complete_shard_simulation": "PASS" if already_complete_pass else "FAIL",
        "global_sentinel_simulation": "PASS" if sentinel_blocked else "FAIL",
        "submission_seal_sha256": seal["submission_seal_sha256"],
    }
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

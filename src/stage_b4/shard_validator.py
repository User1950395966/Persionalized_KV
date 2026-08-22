"""Manifest-derived validator for one completed Stage B.4 shard."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Mapping, Sequence

from src.stage_b3.postrun_validator_v2 import PAIRED_FIELDS, _streaming_violations, validate_h2o_record
from src.stage_b4.runtime_contract import EXPECTED_POLICIES, read_json, read_jsonl, verify_runtime_manifest_seal


def _same(rows: Sequence[Mapping[str, object]], field: str) -> bool:
    return len({str(row.get(field)) for row in rows}) == 1


def validate_shard(full_data_root: Path, shard_id: int) -> dict:
    shard_root = full_data_root.resolve() / "shards" / f"shard_{shard_id:03d}"
    verify_runtime_manifest_seal(shard_root)
    expected_rows = read_jsonl(shard_root / "runtime_contract/runtime_condition_manifest.jsonl")
    expected_by_key = {str(row.get("execution_key", "")): row for row in expected_rows}
    records_path = shard_root / "records/records.jsonl"
    records = read_jsonl(records_path) if records_path.is_file() else []
    keys = [str(row.get("execution_key", "")) for row in records]
    actual_by_key = {key: row for key, row in zip(keys, records)}
    missing = set(expected_by_key) - set(actual_by_key)
    unknown = set(actual_by_key) - set(expected_by_key)
    duplicates = len(keys) - len(set(keys))
    failures = []
    for path in (
        shard_root / "workers/worker_0/failures.jsonl",
        shard_root / "workers/worker_1/failures.jsonl",
        shard_root / "failures/failures.jsonl",
    ):
        if path.is_file():
            failures.extend(read_jsonl(path))
    parser_errors = sum(row.get("parser_execution_status") != "PASS" for row in records)
    invalid_predictions = sum(row.get("prediction_validity_status") == "parsed_but_invalid_prediction" for row in records)
    fallback_count = sum(bool(row.get("fallback")) for row in records)
    runtime_mismatches = Counter()
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in records:
        groups[str(row.get("logical_unit_id", ""))].append(row)
        expected = expected_by_key.get(str(row.get("execution_key", "")))
        if expected is None:
            continue
        aliases = {
            "prompt_text_sha256": row.get("prompt_text_sha256") or row.get("prompt_sha256"),
            "generation_config_sha256": row.get("generation_config_sha256") or row.get("generation_config_hash"),
        }
        for field in PAIRED_FIELDS:
            if aliases.get(field, row.get(field)) != expected.get(field):
                runtime_mismatches[field] += 1
    paired_mismatches = Counter()
    strict_missing = strict_duplicate = cross_worker = 0
    for rows in groups.values():
        strict = [row for row in rows if row.get("policy_name") == EXPECTED_POLICIES[0]]
        strict_missing += int(not strict)
        strict_duplicate += max(0, len(strict) - 1)
        cross_worker += int(len({row.get("worker_id") for row in rows}) != 1)
        if len(rows) != 3:
            paired_mismatches["condition_group_size"] += 1
            continue
        for field in PAIRED_FIELDS:
            record_field = {"prompt_text_sha256": "prompt_sha256", "generation_config_sha256": "generation_config_hash"}.get(field, field)
            if not _same(rows, record_field):
                paired_mismatches[field] += 1
        if len(strict) == 1 and any(row.get("strict_full_reference_key") != strict[0].get("execution_key") for row in rows):
            paired_mismatches["strict_full_reference_key"] += 1
    streaming = [row for row in records if row.get("policy_name") == EXPECTED_POLICIES[1]]
    h2o = [row for row in records if row.get("policy_name") == EXPECTED_POLICIES[2]]
    streaming_failures = Counter(category for row in streaming for category in _streaming_violations(row))
    h2o_failures = Counter(category for row in h2o for category in validate_h2o_record(row))
    progress_path = shard_root / "progress/global_progress.json"
    progress = read_json(progress_path) if progress_path.is_file() else {}
    heartbeats = [
        read_json(shard_root / f"heartbeat/worker_{worker}.json")
        for worker in (0, 1) if (shard_root / f"heartbeat/worker_{worker}.json").is_file()
    ]
    durability_pass = (
        progress.get("status") == "COMPLETED" and len(heartbeats) == 2
        and all(row.get("status") == "COMPLETED" for row in heartbeats)
    )
    expected_policy_count = len(expected_rows) // 3
    policy_counts = Counter(str(row.get("policy_name", "")) for row in records)
    complete = not missing and not unknown and duplicates == 0 and len(records) == len(expected_rows)
    checks = {
        "record_completeness": complete,
        "policy_counts": dict(policy_counts) == {policy: expected_policy_count for policy in EXPECTED_POLICIES},
        "infrastructure": not failures and parser_errors == 0 and fallback_count == 0,
        "durability": durability_pass,
        "paired_input_alignment": not paired_mismatches and not runtime_mismatches,
        "strict_full_reference": strict_missing == 0 and strict_duplicate == 0,
        "worker_partition": cross_worker == 0,
        "streamingllm_invariants": not streaming_failures,
        "h2o_invariants": not h2o_failures,
    }
    status = "PASS" if all(checks.values()) else ("INCOMPLETE" if missing and not failures else "FAIL")
    return {
        "schema_version": 1,
        "validator_name": "stage_b4_shard_validator_v1_no_compression_aware",
        "semantic_parent": "stage_b3_postrun_validator_v2_no_compression_aware",
        "shard_id": shard_id,
        "status": status,
        "checks": {name: "PASS" if value else "FAIL" for name, value in checks.items()},
        "expected_record_count": len(expected_rows),
        "actual_record_count": len(records),
        "policy_counts": dict(policy_counts),
        "missing_record_count": len(missing),
        "unknown_record_count": len(unknown),
        "duplicate_record_count": duplicates,
        "failed_infrastructure_record_count": len(failures),
        "fallback_count": fallback_count,
        "parser_execution_error_count": parser_errors,
        "parsed_but_invalid_prediction_count": invalid_predictions,
        "parsed_but_invalid_prediction_is_infrastructure_failure": False,
        "strict_full_missing_count": strict_missing,
        "strict_full_duplicate_count": strict_duplicate,
        "paired_input_mismatches": dict(paired_mismatches),
        "runtime_artifact_mismatches": dict(runtime_mismatches),
        "cross_worker_logical_units": cross_worker,
        "streamingllm_invariant_failures": dict(streaming_failures),
        "h2o_invariant_failures": dict(h2o_failures),
    }


__all__ = ["validate_shard"]

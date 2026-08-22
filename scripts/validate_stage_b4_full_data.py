#!/usr/bin/env python3
"""Validate all completed Stage B.4 shards using manifest-derived counts."""
from __future__ import annotations

import sys
sys.path.insert(0, "/home/xiaopli2/rzh/model_lamp")

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Mapping, Sequence

from src.stage_b3.postrun_validator_v2 import (
    PAIRED_FIELDS,
    _compression_counts,
    _h2o_telemetry_counts,
    _streaming_violations,
    validate_h2o_record,
)
from src.stage_b4.runtime_contract import EXPECTED_POLICIES, read_json, read_jsonl


VALIDATOR_NAME = "stage_b4_full_data_postrun_validator_manifest_driven"
VALIDATOR_VERSION = 1
SEMANTIC_PARENT = "stage_b3_postrun_validator_v2_no_compression_aware"
SEMANTIC_PARENT_SHA256 = "5b371d89c9b5f81e15b8cfd2b35259d225d38dd93ecd09bf4736811d201ea1d9"


def _same(rows: Sequence[Mapping[str, object]], field: str) -> bool:
    return len({json.dumps(row.get(field), sort_keys=True, default=str) for row in rows}) == 1


def validate(output_root: Path) -> dict:
    output_root = output_root.resolve()
    expected_conditions = read_jsonl(output_root / "runtime_contract/full_data_condition_manifest.jsonl")
    expected_by_key = {str(row.get("execution_key", "")): row for row in expected_conditions}
    records: list[dict] = []
    failures: list[dict] = []
    shard_durability_failures = []
    mapping = read_json(output_root / "submission/array_index_to_shard_id.json")["mapping"]
    for shard_id in mapping.values():
        shard_root = output_root / "shards" / f"shard_{int(shard_id):03d}"
        records.extend(read_jsonl(shard_root / "records/records.jsonl"))
        for path in (
            shard_root / "workers/worker_0/failures.jsonl",
            shard_root / "workers/worker_1/failures.jsonl",
            shard_root / "failures/failures.jsonl",
        ):
            failures.extend(read_jsonl(path))
        progress = read_json(shard_root / "progress/global_progress.json") if (shard_root / "progress/global_progress.json").is_file() else {}
        heartbeats = [
            read_json(shard_root / f"heartbeat/worker_{worker}.json")
            for worker in (0, 1) if (shard_root / f"heartbeat/worker_{worker}.json").is_file()
        ]
        if progress.get("status") != "COMPLETED" or len(heartbeats) != 2 or any(row.get("status") != "COMPLETED" for row in heartbeats):
            shard_durability_failures.append(int(shard_id))
    record_by_key = {str(row.get("execution_key", "")): row for row in records}
    duplicate_records = len(records) - len(record_by_key)
    missing = set(expected_by_key) - set(record_by_key)
    unknown = set(record_by_key) - set(expected_by_key)
    policy_counts = Counter(str(row.get("policy_name", "")) for row in records)
    groups: dict[str, list[dict]] = defaultdict(list)
    alignment = Counter()
    runtime_alignment = Counter()
    parser_errors = fallback_count = invalid_predictions = 0
    for row in records:
        groups[str(row.get("logical_unit_id", ""))].append(row)
        condition = expected_by_key.get(str(row.get("execution_key", "")))
        if condition is None:
            continue
        aliases = {
            "prompt_text_sha256": row.get("prompt_text_sha256") or row.get("prompt_sha256"),
            "generation_config_sha256": row.get("generation_config_sha256") or row.get("generation_config_hash"),
        }
        for field in PAIRED_FIELDS:
            if aliases.get(field, row.get(field)) != condition.get(field):
                runtime_alignment[field] += 1
        parser_errors += int(row.get("parser_execution_status") != "PASS")
        fallback_count += int(bool(row.get("fallback")))
        invalid_predictions += int(row.get("prediction_validity_status") == "parsed_but_invalid_prediction")
    strict_missing = strict_duplicate = 0
    cross_worker = 0
    for logical_id, rows in groups.items():
        strict = [row for row in rows if row.get("policy_name") == EXPECTED_POLICIES[0]]
        strict_missing += int(not strict)
        strict_duplicate += max(0, len(strict) - 1)
        cross_worker += int(len({row.get("worker_id") for row in rows}) != 1)
        if len(rows) != 3:
            alignment["condition_group_size"] += 1
            continue
        for field in PAIRED_FIELDS:
            record_field = {"prompt_text_sha256": "prompt_sha256", "generation_config_sha256": "generation_config_hash"}.get(field, field)
            if not _same(rows, record_field):
                alignment[field] += 1
        if len(strict) == 1 and any(row.get("strict_full_reference_key") != strict[0].get("execution_key") for row in rows):
            alignment["strict_full_reference_key"] += 1
    streaming = [row for row in records if row.get("policy_name") == EXPECTED_POLICIES[1]]
    h2o = [row for row in records if row.get("policy_name") == EXPECTED_POLICIES[2]]
    streaming_failures = Counter(category for row in streaming for category in _streaming_violations(row))
    h2o_failures = Counter(category for row in h2o for category in validate_h2o_record(row))
    telemetry_groups = {
        "ALL_RECORDS": {"count": len(records), "by_policy": dict(policy_counts)},
        "ACTUALLY_COMPRESSED": {
            "count": sum(_compression_counts(rows).get("actually_compressed", 0) for rows in (streaming, h2o)),
            "by_policy": {
                EXPECTED_POLICIES[1]: _compression_counts(streaming).get("actually_compressed", 0),
                EXPECTED_POLICIES[2]: _compression_counts(h2o).get("actually_compressed", 0),
            },
        },
        "NO_COMPRESSION": {
            "count": sum(_compression_counts(rows).get("no_compression", 0) for rows in (streaming, h2o)),
            "by_policy": {
                EXPECTED_POLICIES[1]: _compression_counts(streaming).get("no_compression", 0),
                EXPECTED_POLICIES[2]: _compression_counts(h2o).get("no_compression", 0),
            },
        },
    }
    checks = {
        "record_completeness": len(records) == 120624 and not missing and not unknown and duplicate_records == 0,
        "policy_counts": dict(policy_counts) == {policy: 40208 for policy in EXPECTED_POLICIES},
        "infrastructure": not failures and fallback_count == 0 and parser_errors == 0,
        "durability": not shard_durability_failures,
        "paired_input_alignment": not alignment and not runtime_alignment,
        "strict_full_reference": strict_missing == 0 and strict_duplicate == 0,
        "worker_partition": cross_worker == 0,
        "streamingllm_invariants": not streaming_failures,
        "h2o_invariants": not h2o_failures,
    }
    return {
        "schema_version": 1,
        "validator_name": VALIDATOR_NAME,
        "validator_version": VALIDATOR_VERSION,
        "semantic_parent": SEMANTIC_PARENT,
        "semantic_parent_sha256": SEMANTIC_PARENT_SHA256,
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": {name: "PASS" if value else "FAIL" for name, value in checks.items()},
        "expected_total_records": 120624,
        "actual_total_records": len(records),
        "policy_counts": dict(policy_counts),
        "missing_record_count": len(missing),
        "unknown_record_count": len(unknown),
        "duplicate_record_count": duplicate_records,
        "failed_infrastructure_record_count": len(failures),
        "fallback_count": fallback_count,
        "parser_execution_error_count": parser_errors,
        "parsed_but_invalid_prediction_count": invalid_predictions,
        "parsed_but_invalid_prediction_is_infrastructure_failure": False,
        "strict_full_missing_count": strict_missing,
        "strict_full_duplicate_count": strict_duplicate,
        "paired_input_mismatches": dict(alignment),
        "runtime_artifact_mismatches": dict(runtime_alignment),
        "cross_worker_logical_units": cross_worker,
        "shard_durability_failures": shard_durability_failures,
        "streamingllm_invariant_failures": dict(streaming_failures),
        "streamingllm_compression": _compression_counts(streaming),
        "h2o_invariant_failures": dict(h2o_failures),
        "h2o_telemetry": _h2o_telemetry_counts(h2o),
        "telemetry_groups": telemetry_groups,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--report")
    args = parser.parse_args(argv)
    report = validate(Path(args.output_root))
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report:
        Path(args.report).write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Validate a completed Stage B.3 preflight without changing model outputs."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence


EXPECTED_COUNTS = {
    "full_kv_strict_backend": 60,
    "streamingllm_strict_candidate": 60,
    "h2o_strict_candidate": 60,
}
EXPECTED_TOTAL_RECORDS = 180
PAIRED_FIELDS = (
    "dependency_artifact_id", "dependency_sha256",
    "prompt_artifact_id", "prompt_text_sha256",
    "token_artifact_id", "token_ids_sha256",
    "generation_config_sha256", "gold_reference_id",
    "parser_sha256", "metric_sha256", "model_identifier",
    "tokenizer_identifier", "chat_template_sha256",
)


class AcceptanceError(RuntimeError):
    pass


def canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def sha256_object(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise AcceptanceError(f"expected JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    with path.open("rb") as handle:
        for line_number, raw in enumerate(handle, start=1):
            if not raw.endswith(b"\n"):
                raise AcceptanceError(f"incomplete JSONL tail: {path}:{line_number}")
            if raw.strip():
                value = json.loads(raw.decode("utf-8"))
                if not isinstance(value, dict):
                    raise AcceptanceError(f"non-object JSONL row: {path}:{line_number}")
                rows.append(value)
    return rows


def _equal(rows: Sequence[Mapping[str, object]], field: str) -> bool:
    return len({canonical_json(row.get(field)) for row in rows}) == 1


def validate(output_root: Path) -> dict:
    output_root = output_root.resolve()
    condition_rows = read_jsonl(output_root / "runtime_contract/runtime_condition_manifest.jsonl")
    records = read_jsonl(output_root / "records/records.jsonl")
    condition_by_key = {str(row.get("execution_key", "")): row for row in condition_rows}
    record_by_key = {str(row.get("execution_key", "")): row for row in records}
    failures = []

    def check(name: str, passed: bool, detail: object = None) -> None:
        if not passed:
            failures.append({"check": name, "detail": detail})

    check("condition_manifest_count", len(condition_rows) == EXPECTED_TOTAL_RECORDS, len(condition_rows))
    check("condition_execution_keys_unique", len(condition_by_key) == len(condition_rows) and "" not in condition_by_key)
    check("record_count", len(records) == EXPECTED_TOTAL_RECORDS, len(records))
    check("record_execution_keys_unique", len(record_by_key) == len(records) and "" not in record_by_key)
    check("missing_execution_keys", set(record_by_key) == set(condition_by_key), {
        "missing": sorted(set(condition_by_key) - set(record_by_key)),
        "unknown": sorted(set(record_by_key) - set(condition_by_key)),
    })

    policy_counts = Counter(str(row.get("policy_name", "")) for row in records)
    check("policy_counts", dict(policy_counts) == EXPECTED_COUNTS, dict(policy_counts))
    check("completed_success", all(row.get("completion_status") == "completed_success" for row in records))
    check("fallback_count", not any(bool(row.get("fallback")) for row in records))
    check("runner_parser_execution_errors", not any(row.get("parser_execution_status") != "PASS" for row in records))
    check("legacy_or_approximate_methods", not any(
        row.get("policy_name") not in EXPECTED_COUNTS or row.get("budget") in (96, 192)
        for row in records
    ))
    check("lamp4_absent", not any(row.get("task") == "LaMP-4" for row in records))
    check("shared_prefill_off", all(row.get("shared_prefill") is False for row in records))

    artifact_mismatches = Counter()
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        key = str(record.get("execution_key", ""))
        condition = condition_by_key.get(key)
        if condition is None:
            continue
        groups[str(record.get("logical_unit_id", ""))].append(record)
        aliases = {
            "prompt_text_sha256": record.get("prompt_text_sha256") or record.get("prompt_sha256"),
            "generation_config_sha256": record.get("generation_config_sha256") or record.get("generation_config_hash"),
        }
        for field in PAIRED_FIELDS:
            observed = aliases.get(field, record.get(field))
            if observed != condition.get(field):
                artifact_mismatches[field] += 1
        if sha256_object(record.get("prompt_token_ids")) != condition.get("token_ids_sha256"):
            artifact_mismatches["token_ids_content"] += 1
        if record.get("runtime_contract_id") != condition.get("runtime_contract_id"):
            artifact_mismatches["runtime_contract_id"] += 1
        if record.get("policy_configuration_sha256") != condition.get("policy_configuration_sha256"):
            artifact_mismatches["policy_configuration"] += 1
    check("runtime_artifact_alignment", not artifact_mismatches, dict(artifact_mismatches))

    strict_missing = 0
    strict_duplicate = 0
    paired_mismatch = Counter()
    for rows in groups.values():
        strict = [row for row in rows if row.get("policy_name") == "full_kv_strict_backend"]
        strict_missing += int(len(strict) == 0)
        strict_duplicate += max(0, len(strict) - 1)
        if len(rows) != 3:
            paired_mismatch["condition_group_size"] += 1
            continue
        for field in PAIRED_FIELDS:
            record_field = {
                "prompt_text_sha256": "prompt_sha256",
                "generation_config_sha256": "generation_config_hash",
            }.get(field, field)
            if not _equal(rows, record_field):
                paired_mismatch[field] += 1
        if len(strict) == 1:
            strict_key = strict[0]["execution_key"]
            if any(row.get("strict_full_reference_key") != strict_key for row in rows):
                paired_mismatch["strict_full_reference_key"] += 1
    check("logical_unit_count", len(groups) == 60, len(groups))
    check("strict_full_missing", strict_missing == 0, strict_missing)
    check("strict_full_duplicate", strict_duplicate == 0, strict_duplicate)
    check("paired_input_alignment", not paired_mismatch, dict(paired_mismatch))

    streaming_violations = 0
    h2o_violations = 0
    for row in records:
        checks = dict(row.get("policy_checks") or {})
        policy = row.get("policy_name")
        if policy == "streamingllm_strict_candidate":
            valid = (
                row.get("kv_budget") == 384
                and checks.get("cache_length_within_budget") is True
                and checks.get("position_plan_valid") is True
                and checks.get("sink_retention_rate") == 1.0
                and checks.get("recent_retention_rate") == 1.0
            )
            streaming_violations += int(not valid)
        elif policy == "h2o_strict_candidate":
            valid = (
                row.get("kv_budget") == 384
                and row.get("prefill_mode") == "paper_style_full_prompt"
                and checks.get("cache_length_within_budget") is True
                and checks.get("attention_score_nonempty") is True
                and checks.get("attention_score_finite") is True
                and checks.get("attention_score_nonzero") is True
                and checks.get("attention_score_has_variance") is True
                and checks.get("heavy_selection_not_zero_tie") is True
                and checks.get("paper_style_prefill_valid") is True
                and checks.get("h2o_prefill_mode") == "paper_style_full_prompt"
                and not checks.get("h2o_prefill_fallback_used")
            )
            h2o_violations += int(not valid)
    check("streamingllm_invariants", streaming_violations == 0, streaming_violations)
    check("h2o_invariants", h2o_violations == 0, h2o_violations)

    failure_rows = []
    for path in (
        output_root / "workers/worker_0/failures.jsonl",
        output_root / "workers/worker_1/failures.jsonl",
        output_root / "failures/failures.jsonl",
    ):
        failure_rows.extend(read_jsonl(path))
    check("failed_infrastructure_runs", not failure_rows, len(failure_rows))
    heartbeat_paths = [output_root / f"heartbeat/worker_{worker}.json" for worker in (0, 1)]
    check("heartbeat_present", all(path.is_file() for path in heartbeat_paths), [str(path) for path in heartbeat_paths])
    progress_path = output_root / "progress/global_progress.json"
    progress = read_json(progress_path) if progress_path.is_file() else {}
    check("progress_completed", progress.get("status") == "COMPLETED" and progress.get("completed_records") == 180, progress)
    check("active_workers_zero", progress.get("active_workers") == 0, progress.get("active_workers"))
    resume_path = output_root / "progress/resume_plan.json"
    resume = read_json(resume_path) if resume_path.is_file() else {}
    check("safe_resume_evidence", resume.get("status") == "PASS" and resume.get("duplicate_append_count") == 0, resume)

    invalid_predictions = sum(row.get("prediction_validity_status") == "parsed_but_invalid_prediction" for row in records)
    return {
        "schema_version": 1,
        "status": "PASS" if not failures else "FAIL",
        "expected_total_records": EXPECTED_TOTAL_RECORDS,
        "expected_policy_counts": EXPECTED_COUNTS,
        "observed_policy_counts": dict(policy_counts),
        "failure_count": len(failures),
        "failures": failures,
        "parsed_but_invalid_prediction_count": invalid_predictions,
        "parsed_but_invalid_prediction_is_infrastructure_failure": False,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args(argv)
    output_root = Path(args.output_root).resolve()
    report = validate(output_root)
    report_path = output_root / "postrun_validation/acceptance_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(canonical_json(report))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

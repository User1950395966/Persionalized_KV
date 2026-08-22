"""Read-only Stage B.3 post-run validator with compression-aware H2O checks.

Version 2 preserves all v1 execution, pairing, and policy invariants.  Its only
semantic correction is that the H2O heavy-selection guard applies only when
runtime telemetry says compression actually occurred.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence


VALIDATOR_NAME = "stage_b3_postrun_validator_v2_no_compression_aware"
VALIDATOR_VERSION = "2"
SEMANTIC_CHANGE_ID = "stage_b3_h2o_heavy_selection_requires_actual_compression"
EXPECTED_COUNTS = {
    "full_kv_strict_backend": 60,
    "streamingllm_strict_candidate": 60,
    "h2o_strict_candidate": 60,
}
EXPECTED_TOTAL_RECORDS = 180
PAIRED_FIELDS = (
    "dependency_artifact_id", "dependency_sha256", "prompt_artifact_id",
    "prompt_text_sha256", "token_artifact_id", "token_ids_sha256",
    "generation_config_sha256", "gold_reference_id", "parser_sha256",
    "metric_sha256", "model_identifier", "tokenizer_identifier",
    "chat_template_sha256",
)


class AcceptanceError(RuntimeError):
    """Raised for unreadable or structurally malformed validation inputs."""


def canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def sha256_object(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def jsonl_line_sha256(raw: bytes) -> str:
    """Hash JSONL content using the baseline convention (without line ending)."""
    return hashlib.sha256(raw.rstrip(b"\r\n")).hexdigest()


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


def validate_h2o_record(row: Mapping[str, object]) -> list[str]:
    """Return failure categories for one H2O record without mutating it."""
    checks = row.get("policy_checks")
    if not isinstance(checks, Mapping):
        return ["telemetry_schema_error"]
    failures: list[str] = []
    if row.get("kv_budget") != 384:
        failures.append("h2o_kv_budget_invariant")
    if row.get("shared_prefill") is not False:
        failures.append("h2o_shared_prefill_invariant")
    if row.get("prefill_mode") != "paper_style_full_prompt" or checks.get("h2o_prefill_mode") != "paper_style_full_prompt":
        failures.append("h2o_prefill_mode_invariant")
    if checks.get("cache_length_within_budget") is not True:
        failures.append("h2o_cache_invariant")
    if not all(checks.get(name) is True for name in (
        "attention_score_nonempty", "attention_score_finite", "attention_score_nonzero",
        "attention_score_has_variance",
    )):
        failures.append("h2o_base_score_invariant")
    if checks.get("paper_style_prefill_valid") is not True or checks.get("h2o_prefill_fallback_used") is not False:
        failures.append("h2o_prefill_invariant")

    compressed = checks.get("compression_triggered")
    eviction_count = checks.get("eviction_count")
    telemetry_valid = (
        type(compressed) is bool
        and type(eviction_count) is int
        and eviction_count >= 0
        and compressed == (eviction_count > 0)
    )
    if not telemetry_valid:
        failures.append("telemetry_schema_error")
    elif compressed is True and checks.get("heavy_selection_not_zero_tie") is not True:
        failures.append("h2o_heavy_selection_invariant")
    return failures


def _h2o_telemetry_counts(rows: Sequence[Mapping[str, object]]) -> dict:
    result = Counter({
        "actually_compressed": 0,
        "no_compression": 0,
        "heavy_guard_false_compressed": 0,
        "heavy_guard_false_no_compression": 0,
        "telemetry_schema_violations": 0,
    })
    for row in rows:
        checks = row.get("policy_checks")
        if not isinstance(checks, Mapping):
            result["telemetry_schema_violations"] += 1
            continue
        compressed = checks.get("compression_triggered")
        heavy_guard = checks.get("heavy_selection_not_zero_tie")
        eviction_count = checks.get("eviction_count")
        if type(compressed) is not bool or type(eviction_count) is not int or eviction_count < 0 or compressed != (eviction_count > 0):
            result["telemetry_schema_violations"] += 1
            continue
        if compressed:
            result["actually_compressed"] += 1
            if heavy_guard is not True:
                result["heavy_guard_false_compressed"] += 1
        else:
            result["no_compression"] += 1
            if heavy_guard is not True:
                result["heavy_guard_false_no_compression"] += 1
    return dict(result)


def _streaming_violations(row: Mapping[str, object]) -> list[str]:
    checks = row.get("policy_checks")
    if not isinstance(checks, Mapping):
        return ["streamingllm_telemetry_schema_error"]
    failures = []
    if row.get("kv_budget") != 384:
        failures.append("streamingllm_kv_budget_invariant")
    if row.get("shared_prefill") is not False:
        failures.append("streamingllm_shared_prefill_invariant")
    if checks.get("cache_length_within_budget") is not True:
        failures.append("streamingllm_cache_invariant")
    if checks.get("position_plan_valid") is not True:
        failures.append("streamingllm_position_invariant")
    if checks.get("sink_retention_rate") != 1.0 or checks.get("recent_retention_rate") != 1.0:
        failures.append("streamingllm_retention_invariant")
    return failures


def _compression_counts(rows: Sequence[Mapping[str, object]]) -> dict:
    result = Counter()
    for row in rows:
        checks = row.get("policy_checks")
        value = checks.get("compression_triggered") if isinstance(checks, Mapping) else None
        if value is True:
            result["actually_compressed"] += 1
        elif value is False:
            result["no_compression"] += 1
        else:
            result["unknown"] += 1
    return dict(result)


def verify_baseline_hashes(artifact_manifest_path: Path, record_hashes_path: Path) -> dict:
    """Compare immutable Job artifacts to the correction-root baseline."""
    artifact_manifest = read_json(artifact_manifest_path)
    artifact_entries = artifact_manifest.get("files")
    if not isinstance(artifact_entries, list):
        raise AcceptanceError(f"invalid artifact baseline: {artifact_manifest_path}")
    artifact_mismatches = []
    for entry in artifact_entries:
        if not isinstance(entry, Mapping):
            raise AcceptanceError(f"invalid artifact baseline entry: {artifact_manifest_path}")
        path = Path(str(entry.get("path", "")))
        expected = str(entry.get("sha256", ""))
        actual = sha256_file(path) if path.is_file() else None
        if actual != expected:
            artifact_mismatches.append({"path": str(path), "expected": expected, "actual": actual})

    record_entries = read_jsonl(record_hashes_path)
    record_line_mismatches = []
    trace_mismatches = []
    records_path: Path | None = None
    raw_lines: list[bytes] = []
    for entry in record_entries:
        trace = entry.get("trace")
        if not isinstance(trace, Mapping):
            raise AcceptanceError(f"invalid record trace baseline: {record_hashes_path}")
        trace_path = Path(str(trace.get("path", "")))
        inferred_records = trace_path.parents[1] / "records.jsonl"
        if records_path is None:
            records_path = inferred_records
            raw_lines = records_path.read_bytes().splitlines(keepends=True)
        line_number = entry.get("line_number")
        if type(line_number) is not int or line_number < 1 or line_number > len(raw_lines):
            record_line_mismatches.append({"execution_key": entry.get("execution_key"), "reason": "invalid_line_number"})
        else:
            actual_line = jsonl_line_sha256(raw_lines[line_number - 1])
            if actual_line != entry.get("record_line_sha256"):
                record_line_mismatches.append({"execution_key": entry.get("execution_key"), "expected": entry.get("record_line_sha256"), "actual": actual_line})
        actual_trace = sha256_file(trace_path) if trace_path.is_file() else None
        if actual_trace != trace.get("sha256"):
            trace_mismatches.append({"path": str(trace_path), "expected": trace.get("sha256"), "actual": actual_trace})
    return {
        "status": "PASS" if not artifact_mismatches and not record_line_mismatches and not trace_mismatches else "FAIL",
        "baseline_artifact_count": len(artifact_entries),
        "baseline_record_count": len(record_entries),
        "artifact_mismatches": artifact_mismatches,
        "record_line_mismatches": record_line_mismatches,
        "trace_mismatches": trace_mismatches,
    }


def validate(output_root: Path) -> dict:
    """Validate a completed preflight root without creating or changing files."""
    output_root = output_root.resolve()
    condition_rows = read_jsonl(output_root / "runtime_contract/runtime_condition_manifest.jsonl")
    records = read_jsonl(output_root / "records/records.jsonl")
    condition_by_key = {str(row.get("execution_key", "")): row for row in condition_rows}
    record_by_key = {str(row.get("execution_key", "")): row for row in records}
    failures: list[dict] = []
    check_statuses: dict[str, str] = {}

    def check(name: str, passed: bool, detail: object = None) -> None:
        check_statuses[name] = "PASS" if passed else "FAIL"
        if not passed:
            failures.append({"check": name, "detail": detail})

    check("condition_manifest_count", len(condition_rows) == EXPECTED_TOTAL_RECORDS, len(condition_rows))
    check("condition_execution_keys_unique", len(condition_by_key) == len(condition_rows) and "" not in condition_by_key)
    check("record_count", len(records) == EXPECTED_TOTAL_RECORDS, len(records))
    check("record_execution_keys_unique", len(record_by_key) == len(records) and "" not in record_by_key)
    missing_keys = sorted(set(condition_by_key) - set(record_by_key))
    unknown_keys = sorted(set(record_by_key) - set(condition_by_key))
    check("missing_execution_keys", not missing_keys and not unknown_keys, {"missing": missing_keys, "unknown": unknown_keys})

    policy_counts = Counter(str(row.get("policy_name", "")) for row in records)
    check("policy_counts", dict(policy_counts) == EXPECTED_COUNTS, dict(policy_counts))
    check("completed_success", all(row.get("completion_status") == "completed_success" for row in records))
    fallback_count = sum(bool(row.get("fallback")) for row in records)
    parser_execution_error_count = sum(row.get("parser_execution_status") != "PASS" for row in records)
    check("fallback_count", fallback_count == 0, fallback_count)
    check("runner_parser_execution_errors", parser_execution_error_count == 0, parser_execution_error_count)
    check("legacy_or_approximate_methods", not any(row.get("policy_name") not in EXPECTED_COUNTS or row.get("budget") in (96, 192) for row in records))
    check("lamp4_absent", not any(row.get("task") == "LaMP-4" for row in records))
    check("shared_prefill_off", all(row.get("shared_prefill") is False for row in records))

    artifact_mismatches = Counter()
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        key = str(record.get("execution_key", ""))
        condition = condition_by_key.get(key)
        if condition is None:
            continue
        logical_id = str(record.get("logical_unit_id", ""))
        groups[logical_id].append(record)
        aliases = {
            "prompt_text_sha256": record.get("prompt_text_sha256") or record.get("prompt_sha256"),
            "generation_config_sha256": record.get("generation_config_sha256") or record.get("generation_config_hash"),
        }
        for field in PAIRED_FIELDS:
            if aliases.get(field, record.get(field)) != condition.get(field):
                artifact_mismatches[field] += 1
        if sha256_object(record.get("prompt_token_ids")) != condition.get("token_ids_sha256"):
            artifact_mismatches["token_ids_content"] += 1
        if record.get("runtime_contract_id") != condition.get("runtime_contract_id"):
            artifact_mismatches["runtime_contract_id"] += 1
        if record.get("policy_configuration_sha256") != condition.get("policy_configuration_sha256"):
            artifact_mismatches["policy_configuration"] += 1
    check("runtime_artifact_alignment", not artifact_mismatches, dict(artifact_mismatches))

    strict_missing = strict_duplicate = 0
    paired_mismatch = Counter()
    worker_by_unit: dict[str, set[object]] = defaultdict(set)
    for logical_id, rows in groups.items():
        strict = [row for row in rows if row.get("policy_name") == "full_kv_strict_backend"]
        strict_missing += int(len(strict) == 0)
        strict_duplicate += max(0, len(strict) - 1)
        worker_by_unit[logical_id].update(row.get("worker_id") for row in rows)
        if len(rows) != 3:
            paired_mismatch["condition_group_size"] += 1
            continue
        for field in PAIRED_FIELDS:
            record_field = {"prompt_text_sha256": "prompt_sha256", "generation_config_sha256": "generation_config_hash"}.get(field, field)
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
    worker_ids = {row.get("worker_id") for row in records}
    worker_partition_violations = sum(len(ids) != 1 for ids in worker_by_unit.values())
    check("worker_partition", worker_ids == {0, 1} and worker_partition_violations == 0, {"workers": sorted(worker_ids), "cross_worker_units": worker_partition_violations})

    streaming_rows = [row for row in records if row.get("policy_name") == "streamingllm_strict_candidate"]
    h2o_rows = [row for row in records if row.get("policy_name") == "h2o_strict_candidate"]
    streaming_failure_categories = Counter(category for row in streaming_rows for category in _streaming_violations(row))
    h2o_failure_categories = Counter(category for row in h2o_rows for category in validate_h2o_record(row))
    h2o_counts = _h2o_telemetry_counts(h2o_rows)
    streaming_counts = _compression_counts(streaming_rows)
    check("streamingllm_invariants", not streaming_failure_categories, dict(streaming_failure_categories))
    check("h2o_invariants", not h2o_failure_categories, dict(h2o_failure_categories))
    check("h2o_prefill_mode", not h2o_failure_categories.get("h2o_prefill_mode_invariant"), h2o_failure_categories.get("h2o_prefill_mode_invariant", 0))
    check("h2o_shared_prefill", not h2o_failure_categories.get("h2o_shared_prefill_invariant"), h2o_failure_categories.get("h2o_shared_prefill_invariant", 0))

    failure_rows = []
    for path in (output_root / "workers/worker_0/failures.jsonl", output_root / "workers/worker_1/failures.jsonl", output_root / "failures/failures.jsonl"):
        failure_rows.extend(read_jsonl(path))
    check("failed_infrastructure_runs", not failure_rows, len(failure_rows))
    heartbeat_paths = [output_root / f"heartbeat/worker_{worker}.json" for worker in (0, 1)]
    heartbeat_data = [read_json(path) for path in heartbeat_paths if path.is_file()]
    check("heartbeat_present", len(heartbeat_data) == 2 and all(item.get("status") == "COMPLETED" for item in heartbeat_data), [str(path) for path in heartbeat_paths])
    progress_path = output_root / "progress/global_progress.json"
    progress = read_json(progress_path) if progress_path.is_file() else {}
    check("progress_completed", progress.get("status") == "COMPLETED" and progress.get("completed_records") == 180, progress)
    check("active_workers_zero", progress.get("active_workers") == 0, progress.get("active_workers"))
    resume_path = output_root / "progress/resume_plan.json"
    resume = read_json(resume_path) if resume_path.is_file() else {}
    check("safe_resume_evidence", resume.get("status") == "PASS" and resume.get("duplicate_append_count") == 0, resume)

    invalid_predictions = sum(row.get("prediction_validity_status") == "parsed_but_invalid_prediction" for row in records)
    return {
        "schema_version": 2,
        "validator_name": VALIDATOR_NAME,
        "validator_version": VALIDATOR_VERSION,
        "semantic_change_id": SEMANTIC_CHANGE_ID,
        "status": "PASS" if not failures else "FAIL",
        "expected_total_records": EXPECTED_TOTAL_RECORDS,
        "actual_total_records": len(records),
        "expected_policy_counts": EXPECTED_COUNTS,
        "observed_policy_counts": dict(policy_counts),
        "missing_record_count": len(missing_keys),
        "duplicate_record_count": len(records) - len(record_by_key),
        "failed_infrastructure_record_count": len(failure_rows),
        "fallback_count": fallback_count,
        "parser_execution_error_count": parser_execution_error_count,
        "parsed_but_invalid_prediction_count": invalid_predictions,
        "parsed_but_invalid_prediction_is_infrastructure_failure": False,
        "paired_input_mismatches": dict(paired_mismatch),
        "runtime_artifact_mismatches": dict(artifact_mismatches),
        "strict_full_missing_count": strict_missing,
        "strict_full_duplicate_count": strict_duplicate,
        "streamingllm_invariant_failures": dict(streaming_failure_categories),
        "streamingllm_compression": streaming_counts,
        "h2o_invariant_failures": dict(h2o_failure_categories),
        "h2o_telemetry": h2o_counts,
        "worker_partition": {"worker_ids": sorted(worker_ids), "cross_worker_logical_units": worker_partition_violations, "logical_unit_count": len(worker_by_unit)},
        "check_statuses": check_statuses,
        "failure_count": len(failures),
        "failures": failures,
    }

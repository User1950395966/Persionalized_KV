"""Deterministically merge completed Stage C strict-KV array shards."""
from __future__ import annotations

import argparse
import csv
import os

from src.utils.io import read_json, read_jsonl, read_yaml, write_csv, write_json, write_jsonl


TASKS = ["LaMP-1", "LaMP-2", "LaMP-3", "LaMP-4", "LaMP-5", "LaMP-7"]
PROMPT_METHODS = ["no_profile", "rag", "proper_style_pag"]
POLICIES = [
    "full_kv_strict_backend",
    "streamingllm_strict_candidate",
    "h2o_strict_candidate",
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Merge successful strict Stage C array shards.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args(argv)


def _write_markdown(path: str, aggregate: list[dict], check: dict) -> None:
    lines = [
        "# Strict KV 10-sample LaMP Stage C",
        "",
        "- This is an end-to-end sanity result, not a paper-final performance comparison.",
        "- Strict compression deltas use `full_kv_strict_backend` only.",
        "- Frozen SDPA values are diagnostic anchors only.",
        "- Formal strict policy names remain locked.",
        "",
        "| Task | Method | Policy | Metric | Score | Strict Full | Compression Delta | Planned | Completed | Invalid | Failures |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate:
        def fmt(value):
            return "" if value is None else "{:.6f}".format(float(value))
        lines.append(
            "| {task} | {method} | {policy} | {metric} | {score} | {strict_full} | {delta} | {planned} | {completed} | {invalid} | {failures} |".format(
                task=row["task"],
                method=row["prompt_method"],
                policy=row["policy"],
                metric=row["metric"],
                score=fmt(row.get("score")),
                strict_full=fmt(row.get("strict_full_score")),
                delta=fmt(row.get("compression_delta")),
                planned=row.get("planned_sample_count", row.get("expected_sample_count")),
                completed=row.get("completed_sample_count", row.get("valid_sample_count")),
                invalid=row.get("invalid_prediction_count", 0),
                failures=row.get("failure_count", 0),
            )
        )
    lines.extend(["", "## Checks", ""])
    for item in check.get("checks", []):
        note = item.get("note")
        suffix = ": " + str(note) if note else ""
        lines.append("- {} `{}`{}".format(item["status"], item["name"], suffix))
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = read_yaml(args.config)
    root = os.path.abspath(args.output_dir)
    checks = []

    def add(name: str, passed: bool, note: str = "") -> None:
        checks.append({"name": name, "status": "PASS" if passed else "FAIL", "note": note})

    aggregate = []
    backend_delta = []
    compression = []
    records = []
    failures = []
    shard_index = []
    manifest_hashes = set()
    config_hashes = set()
    unavailable_metric_details = []
    expected_shards = [(task, method) for task in TASKS for method in PROMPT_METHODS]
    for task, method in expected_shards:
        shard = os.path.join(root, "shards", task, method)
        manifest_path = os.path.join(shard, "run_manifest.json")
        check_path = os.path.join(shard, "strict_kv_lamp_10sample_check.json")
        readiness_path = os.path.join(shard, "readiness.json")
        shard_ok = all(os.path.exists(path) for path in [manifest_path, check_path, readiness_path])
        if not shard_ok:
            add("shard_artifacts_present_{}_{}".format(task, method), False, shard)
            continue
        manifest = read_json(manifest_path)
        shard_check = read_json(check_path)
        readiness = read_json(readiness_path)
        for warning in shard_check.get("warning_items", []):
            if warning.get("name") == "aggregate_metric_unavailable_due_to_invalid_predictions":
                unavailable_metric_details.append(str(warning.get("note") or "{}/{}".format(task, method)))
        passed = manifest.get("status") == "PASS" and shard_check.get("status") == "PASS" and readiness.get("state") == "READY_FOR_STRICT_REPRODUCTION_AUDIT"
        add("shard_passed_{}_{}".format(task, method), passed)
        aggregate_path = os.path.join(shard, "aggregate_results.json")
        backend_path = os.path.join(shard, "backend_delta_report.csv")
        compression_path = os.path.join(shard, "compression_delta_report.csv")
        if not os.path.exists(aggregate_path):
            add("shard_aggregate_present_{}_{}".format(task, method), False)
            continue
        rows = read_json(aggregate_path)
        add("shard_aggregate_shape_{}_{}".format(task, method), len(rows) == len(POLICIES))
        aggregate.extend(rows)
        manifest_hashes.add(str(manifest.get("sample_manifest_hash", "")))
        config_hashes.add(str(manifest.get("config_hash", "")))
        shard_index.append({"task": task, "prompt_method": method, "path": shard, "status": manifest.get("status")})
        for policy in POLICIES:
            per_path = os.path.join(shard, "per_sample", task, "{}__{}.jsonl".format(method, policy))
            if not os.path.exists(per_path):
                add("per_sample_present_{}_{}_{}".format(task, method, policy), False, per_path)
                continue
            rows_for_policy = read_jsonl(per_path)
            add("per_sample_count_{}_{}_{}".format(task, method, policy), len(rows_for_policy) == 10)
            records.extend(rows_for_policy)
        failure_path = os.path.join(shard, "failures.jsonl")
        if os.path.exists(failure_path):
            failures.extend(read_jsonl(failure_path))
        for source, destination in [(backend_path, backend_delta), (compression_path, compression)]:
            if not os.path.exists(source):
                continue
            with open(source, "r", encoding="utf-8", newline="") as handle:
                destination.extend(list(csv.DictReader(handle)))

    unique_records = {(row.get("task"), row.get("prompt_method"), row.get("policy"), row.get("sample_key")) for row in records}
    expected_records = len(TASKS) * len(PROMPT_METHODS) * 10 * len(POLICIES)
    add("all_shards_present", len(shard_index) == len(expected_shards), "expected={}".format(len(expected_shards)))
    add("aggregate_row_count", len(aggregate) == len(expected_shards) * len(POLICIES), "count={}".format(len(aggregate)))
    add("record_count", len(records) == expected_records and len(unique_records) == expected_records, "count={}".format(len(records)))
    add("manifest_hash_aligned", len(manifest_hashes) == 1)
    add("config_hash_aligned", len(config_hashes) == 1)
    add("no_record_fallback", all(not bool(row.get("fallback_to_full_kv")) and not bool(row.get("zero_score_fallback")) and not bool(row.get("shared_index_fallback")) for row in records))
    add("formal_names_locked", all(not bool(row.get("formal_strict_registry_name_unlocked")) for row in records))
    add("strict_reference_only", all(row.get("strict_compression_reference") == "full_kv_strict_backend" for row in records))
    parser_failures = [row for row in records if row.get("prediction_validity_status") == "parser_failure"]
    invalid_predictions = [row for row in records if row.get("prediction_validity_status") == "parsed_but_invalid_prediction"]
    add("no_parser_failures", not parser_failures, "count={}".format(len(parser_failures)))
    if invalid_predictions:
        checks.append({"name": "parsed_but_invalid_predictions", "status": "WARN", "note": "count={}".format(len(invalid_predictions))})
    if unavailable_metric_details:
        checks.append({
            "name": "aggregate_metric_unavailable_due_to_invalid_predictions",
            "status": "WARN",
            "note": ", ".join(sorted(set(unavailable_metric_details))),
        })
    status = "PASS" if all(item["status"] != "FAIL" for item in checks) else "FAIL"
    readiness_state = "READY_FOR_STRICT_REPRODUCTION_AUDIT" if status == "PASS" else "STAGE_C_SANITY_FAILED"
    check = {"status": status, "stage": "sanity", "checks": checks, "failed_items": [item for item in checks if item["status"] == "FAIL"], "warning_items": [item for item in checks if item["status"] == "WARN"]}
    write_json(os.path.join(root, "strict_kv_lamp_10sample_check.json"), check)
    write_json(os.path.join(root, "aggregate_results.json"), aggregate)
    write_csv(os.path.join(root, "aggregate_results.csv"), aggregate, list(aggregate[0].keys()) if aggregate else ["task"])
    write_json(os.path.join(root, "backend_delta_report.json"), backend_delta)
    write_json(os.path.join(root, "compression_delta_report.json"), compression)
    write_jsonl(os.path.join(root, "per_sample_index.jsonl"), records)
    write_jsonl(os.path.join(root, "failures.jsonl"), failures)
    write_json(os.path.join(root, "shard_index.json"), shard_index)
    write_json(os.path.join(root, "readiness.json"), {"state": readiness_state, "formal_strict_names_unlocked": False, "strict_reproduction_ready": False, "stage_c_sanity_passed": status == "PASS"})
    write_json(os.path.join(root, "run_manifest.json"), {"status": status, "stage": "sanity", "output_dir": root, "config_path": os.path.abspath(args.config), "sample_manifest_hashes": sorted(manifest_hashes), "config_hashes": sorted(config_hashes), "strict_full_reference": "full_kv_strict_backend", "formal_strict_names_unlocked": False, "strict_reproduction_ready": False, "readiness_state": readiness_state, "shard_index": shard_index})
    _write_markdown(os.path.join(root, "strict_kv_lamp_10sample.md"), aggregate, check)
    print("status={} readiness={} output_dir={}".format(status, readiness_state, root))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

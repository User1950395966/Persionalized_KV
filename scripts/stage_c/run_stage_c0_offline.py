#!/usr/bin/env python3
"""Run the sealed Stage C.0-A CPU/offline evidence-mining protocol."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.kv_innovation.analysis.artifact_audit import (  # noqa: E402
    InputRegistry,
    verify_primary_authorities,
)
from src.kv_innovation.analysis.outcome_association import (  # noqa: E402
    invalid_comparison_table,
    paired_policy_difference_table,
    quality_association_table,
)
from src.kv_innovation.analysis.retention import (  # noqa: E402
    H2O,
    STREAMING,
    load_trace,
    prompt_end_layouts,
    region_retention_rows,
)
from src.kv_innovation.analysis.semantic_regions import (  # noqa: E402
    FrozenByteLevelDecoder,
    annotate_frozen_prompt,
    canonical_hash,
)
from src.kv_innovation.analysis.task_signature import TASK_SIGNATURES, task_signature_rows  # noqa: E402


TASKS = ("LaMP-1", "LaMP-2", "LaMP-3", "LaMP-5", "LaMP-7")
FORMAL_METHODS = ("rag", "proper_style_pag")
B3_METHODS = ("no_profile", "icl_recent", "rag", "proper_style_pag")
POLICIES = (STREAMING, H2O)
BUDGETS = (96, 192, 384)
FULL = "full_kv_strict_backend"
ADDITIVE_PREFIXES = (
    "docs/stage_c/",
    "src/kv_innovation/",
    "scripts/stage_c/",
    "tests/kv_innovation/",
    "outputs/stage_c0_",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--skip-b3", action="store_true", help="Testing only; final protocol must include B.3 sanity.")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_csv_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def csv_bool(value: object) -> bool:
    if value in (True, "True", "true", "1", 1):
        return True
    if value in (False, "False", "false", "0", 0):
        return False
    raise RuntimeError(f"INVALID_FROZEN_BOOLEAN: {value!r}")


def text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
                for key, value in row.items()
            })


def git_non_stage_c_status(project_root: Path) -> list[str]:
    result = subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=project_root,
        check=True,
        text=True,
        capture_output=True,
    )
    kept = []
    for line in result.stdout.splitlines():
        path = line[3:]
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        if not any(path.startswith(prefix) for prefix in ADDITIVE_PREFIXES):
            kept.append(line)
    return kept


def validate_annotation(annotation: dict) -> None:
    task = annotation["task"]
    method = annotation["method"]
    regions = {row["region"] for row in annotation["char_regions"]}
    required = {"SYSTEM_OR_TASK_INSTRUCTION", "OUTPUT_CONSTRAINT", "STRUCTURAL_DELIMITER"}
    required.add("CURRENT_QUERY" if task == "LaMP-1" else "CURRENT_CONTENT")
    if task in {"LaMP-1", "LaMP-2", "LaMP-3"}:
        required.add("CANDIDATE_OR_LABEL_SPACE")
    if method == "proper_style_pag":
        required |= {"USER_PROFILE", "RETRIEVED_HISTORY"}
    elif method == "rag":
        required.add("RETRIEVED_HISTORY")
    elif method == "icl_recent":
        required.add("ICL_HISTORY")
    missing = required - regions
    if missing:
        raise RuntimeError(f"TASK_METHOD_REQUIRED_REGION_MISSING: {task}/{method}: {sorted(missing)}")
    if method == "proper_style_pag" and any(
        row["region"] == "USER_PROFILE" and row["component"] == "retrieved_history"
        for row in annotation["char_regions"]
    ):
        raise RuntimeError("PAG_PROFILE_HISTORY_NOT_DISTINCT")
    if annotation["region_annotation_coverage"] != 1.0:
        raise RuntimeError("REGION_ANNOTATION_COVERAGE_NOT_COMPLETE")


def metric_preservation_delta(strict: dict, compressed: dict) -> float | None:
    strict_value = strict.get("metric_contribution")
    compressed_value = compressed.get("metric_contribution")
    if strict_value is None or compressed_value is None:
        return None
    if compressed.get("metric_direction") == "lower_is_better":
        return float(strict_value) - float(compressed_value)
    return float(compressed_value) - float(strict_value)


def register_and_load_prompt_input(path: Path, registry: InputRegistry) -> dict:
    registry.register(
        path,
        artifact_type="formal_pilot_frozen_prompt_and_tokens",
        source_stage="FORMAL_PILOT",
        authority_level="PRIMARY_TELEMETRY_REFERENCED_BY_SEALED_RECORD",
    )
    return json.loads(path.read_text(encoding="utf-8"))


def formal_population(authority: dict, registry: InputRegistry, decoder: FrozenByteLevelDecoder, annotation_handle) -> tuple[list[dict], dict]:
    formal_root = Path(authority["formal_root"])
    record_paths = sorted(formal_root.glob("shards/shard_*/records.jsonl"))
    if len(record_paths) != 10:
        raise RuntimeError(f"FORMAL_RECORD_FILE_COUNT_MISMATCH: {len(record_paths)}")
    records = [row for path in record_paths for row in read_jsonl(path)]
    if len(records) != 3500:
        raise RuntimeError(f"FORMAL_RECORD_COUNT_MISMATCH: {len(records)}")
    stage_a_csv = Path(authority["stage_a_root"]) / "compression_analysis/compression_analysis.csv"
    registry.register(
        stage_a_csv,
        artifact_type="stage_a_parser_v1_compression_analysis",
        source_stage="STAGE_A",
        authority_level="PRIMARY_STAGE_A_ANALYSIS_AUTHORITY",
    )
    stage_a_rows = [row for row in read_csv_rows(stage_a_csv) if row["parser_version"] == "parser_v1"]
    if len(stage_a_rows) != 3000:
        raise RuntimeError(f"STAGE_A_PARSER_V1_COMPRESSION_ROW_COUNT_MISMATCH: {len(stage_a_rows)}")
    stage_a_map = {
        (row["task"], row["method"], row["sample_key"], row["policy"], int(row["budget"])): row
        for row in stage_a_rows
    }
    if len(stage_a_map) != 3000:
        raise RuntimeError("STAGE_A_COMPRESSION_IDENTITY_DUPLICATE")
    context_groups = defaultdict(list)
    for row in records:
        key = (row["task"], row["prompt_method"], str(row["sample_id"]))
        context_groups[key].append(row)
    expected_contexts = len(TASKS) * len(FORMAL_METHODS) * 50
    if len(context_groups) != expected_contexts or any(len(group) != 7 for group in context_groups.values()):
        raise RuntimeError("FORMAL_CONTEXT_OR_RUN_MULTIPLICITY_MISMATCH")

    annotations = {}
    prompt_payloads = {}
    ambiguous = 0
    normalization_differences = 0
    for key, group in sorted(context_groups.items()):
        strict = [row for row in group if row["policy"] == FULL]
        if len(strict) != 1:
            raise RuntimeError(f"STRICT_FULL_PAIR_COUNT_MISMATCH: {key}")
        prompt_paths = {row["prompt_token_ids_ref"] for row in group}
        if len(prompt_paths) != 1:
            raise RuntimeError(f"FORMAL_PROMPT_INPUT_PATH_MISMATCH: {key}")
        payload = register_and_load_prompt_input(Path(next(iter(prompt_paths))), registry)
        if payload["task"] != key[0] or payload["prompt_method"] != key[1]:
            raise RuntimeError(f"FORMAL_PROMPT_METADATA_MISMATCH: {key}")
        token_ids = [int(value) for value in payload["prompt_token_ids"]]
        if canonical_hash(token_ids) != strict[0]["prompt_token_sha256"]:
            raise RuntimeError(f"FORMAL_FROZEN_TOKEN_IDS_MISMATCH: {key}")
        if canonical_hash(payload["raw_prompt"]) != strict[0]["prompt_sha256"]:
            raise RuntimeError(f"FORMAL_FROZEN_PROMPT_HASH_MISMATCH: {key}")
        annotation = annotate_frozen_prompt(
            decoder,
            token_ids,
            payload["rendered_prompt"],
            payload["raw_prompt"],
            key[0],
            key[1],
        )
        validate_annotation(annotation)
        annotation.update({"evidence_source": "FORMAL_PILOT", "sample_id": key[2]})
        annotation_handle.write(json.dumps(annotation, sort_keys=True) + "\n")
        annotations[key] = annotation
        prompt_payloads[key] = payload
        ambiguous += annotation["boundary_ambiguous_token_count"]
        normalization_differences += int(annotation["tokenizer_normalization_difference"])

    retention_rows = []
    compressed_records = [row for row in records if row["policy"] in POLICIES]
    expected_cells = {(task, method, policy, budget) for task in TASKS for method in FORMAL_METHODS for policy in POLICIES for budget in BUDGETS}
    seen_cells = defaultdict(int)
    compressed_count = 0
    no_compression_count = 0
    trace_count = 0
    for record in compressed_records:
        key = (record["task"], record["prompt_method"], str(record["sample_id"]))
        annotation = annotations[key]
        payload = prompt_payloads[key]
        token_ids = payload["prompt_token_ids"]
        budget = int(record["kv_budget"])
        cell = (key[0], key[1], record["policy"], budget)
        seen_cells[cell] += 1
        trace_path = Path(record["trace_path"])
        registry.register(
            trace_path,
            artifact_type="formal_pilot_kv_trace",
            source_stage="FORMAL_PILOT",
            authority_level="PRIMARY_TELEMETRY_REFERENCED_BY_SEALED_RECORD",
        )
        trace = load_trace(trace_path)
        trace_count += 1
        if trace.get("prompt_token_ids") != token_ids:
            raise RuntimeError(f"TRACE_FROZEN_TOKEN_IDS_MISMATCH: {record['record_id']}")
        triggered = record.get("policy_checks", {}).get("compression_triggered")
        if not isinstance(triggered, bool):
            raise RuntimeError(f"COMPRESSION_TRIGGERED_MISSING_OR_NONBOOLEAN: {record['record_id']}")
        stage_a_key = (key[0], key[1], record["sample_key"], record["policy"], budget)
        stage_a = stage_a_map.get(stage_a_key)
        if stage_a is None:
            raise RuntimeError(f"STAGE_A_COMPRESSION_IDENTITY_MISSING: {record['record_id']}")
        ever_compressed = csv_bool(stage_a["ever_compressed"])
        prefill_compressed = csv_bool(stage_a["prefill_compressed"])
        decode_compressed = csv_bool(stage_a["decode_compressed"])
        if triggered != ever_compressed:
            raise RuntimeError(f"SEALED_RECORD_STAGE_A_COMPRESSION_STATUS_MISMATCH: {record['record_id']}")
        if prefill_compressed != (len(token_ids) > budget):
            raise RuntimeError(f"STAGE_A_PREFILL_COMPRESSION_PROMPT_LENGTH_MISMATCH: {record['record_id']}")
        if ever_compressed:
            compressed_count += 1
            stratum = "ACTUALLY_COMPRESSED"
        else:
            no_compression_count += 1
            stratum = "NO_COMPRESSION"
        layouts, extra = prompt_end_layouts(trace, record["policy"], len(token_ids), budget)
        strict = next(row for row in context_groups[key] if row["policy"] == FULL)
        metric_delta = metric_preservation_delta(strict, record)
        common = {
            "evidence_source": "FORMAL_PILOT_PRIMARY",
            "task": key[0],
            "prompt_method": key[1],
            "sample_id": key[2],
            "record_id": record["record_id"],
            "policy": record["policy"],
            "kv_budget": budget,
            "prompt_token_count": len(token_ids),
            "compression_triggered": triggered,
            "prefill_compressed": prefill_compressed,
            "decode_compressed": decode_compressed,
            "compression_phase": (
                "PREFILL_AND_DECODE" if prefill_compressed and decode_compressed
                else "PREFILL_ONLY" if prefill_compressed
                else "DECODE_ONLY" if decode_compressed
                else "NO_COMPRESSION"
            ),
            "compression_stratum": stratum,
            "prediction_exact_match_to_strict_full": record["prediction_exact_match_to_strict_full"],
            "generated_token_exact_match_to_strict_full": record["generated_token_exact_match_to_strict_full"],
            "metric_contribution": record["metric_contribution"],
            "strict_full_metric_contribution": strict["metric_contribution"],
            "metric_preservation_delta": metric_delta,
            "prediction_validity_status": record["prediction_validity_status"],
            "parser_execution_error": bool(record.get("parser_error")),
        }
        for region_row in region_retention_rows(
            annotation["region_weights"], layouts, len(token_ids), extra.get("sink_positions"), extra.get("recent_positions")
        ):
            retention_rows.append({**common, **region_row})
    if set(seen_cells) != expected_cells or any(value != 50 for value in seen_cells.values()):
        raise RuntimeError("FORMAL_TASK_METHOD_POLICY_BUDGET_COVERAGE_MISMATCH")
    return retention_rows, {
        "formal_pilot_analyzed_record_count": len(records),
        "formal_pilot_analyzed_context_count": len(context_groups),
        "formal_compressed_policy_record_count": len(compressed_records),
        "actually_compressed_count": compressed_count,
        "no_compression_count": no_compression_count,
        "formal_trace_count": trace_count,
        "formal_missing_compressed_metric_contribution_count": sum(
            row.get("metric_contribution") is None for row in compressed_records
        ),
        "formal_annotation_count": len(annotations),
        "formal_boundary_ambiguous_token_count": ambiguous,
        "formal_explicit_nfc_normalization_prompt_count": normalization_differences,
        "task_method_policy_budget_coverage": len(seen_cells),
    }


def load_b1r_indexes(b1r_root: Path) -> tuple[dict, dict]:
    prompts = read_jsonl(b1r_root / "prompts/index/full_prompt_artifact_index.jsonl")
    tokens = read_jsonl(b1r_root / "tokens/index/full_token_artifact_index.jsonl")
    return ({row["logical_unit_id"]: row for row in prompts}, {row["logical_unit_id"]: row for row in tokens})


def b3_population(authority: dict, registry: InputRegistry, decoder: FrozenByteLevelDecoder, annotation_handle) -> tuple[list[dict], dict]:
    b3_root = Path(authority["stage_b3_root"])
    records_path = b3_root / "records/records.jsonl"
    records = read_jsonl(records_path)
    if len(records) != 180:
        raise RuntimeError(f"STAGE_B3_RECORD_COUNT_MISMATCH: {len(records)}")
    b1r_root = Path(authority["stage_b1r_root"])
    prompt_index, token_index = load_b1r_indexes(b1r_root)
    contexts = defaultdict(list)
    for row in records:
        contexts[row["logical_unit_id"]].append(row)
    if len(contexts) != 60 or any(len(group) != 3 for group in contexts.values()):
        raise RuntimeError("STAGE_B3_CONTEXT_OR_RUN_MULTIPLICITY_MISMATCH")
    annotations = {}
    tokens_by_context = {}
    strict_by_context = {}
    ambiguous = 0
    normalization_differences = 0
    for logical_unit, group in sorted(contexts.items()):
        strict_rows = [row for row in group if row["policy"] == FULL]
        if len(strict_rows) != 1:
            raise RuntimeError(f"STAGE_B3_STRICT_PAIR_COUNT_MISMATCH: {logical_unit}")
        strict = strict_rows[0]
        prompt_row = prompt_index.get(logical_unit)
        token_row = token_index.get(logical_unit)
        if not prompt_row or not token_row:
            raise RuntimeError(f"STAGE_B3_B1R_IDENTITY_JOIN_MISSING: {logical_unit}")
        prompt_path = Path(prompt_row["prompt_text_path"])
        token_path = Path(token_row["token_ids_path"])
        registry.register(
            prompt_path,
            artifact_type="stage_b1r_frozen_prompt_text",
            source_stage="STAGE_B1R",
            authority_level="PRIMARY_SEALED_AUTHORITY",
            expected_sha256=prompt_row["prompt_text_sha256"],
        )
        registry.register(
            token_path,
            artifact_type="stage_b1r_frozen_token_array",
            source_stage="STAGE_B1R",
            authority_level="PRIMARY_SEALED_AUTHORITY",
            expected_sha256=token_row["token_file_sha256"],
        )
        raw_prompt = prompt_path.read_text(encoding="utf-8")
        token_ids = [int(value) for value in json.loads(token_path.read_text(encoding="utf-8"))]
        if canonical_hash(token_ids) != token_row["token_ids_sha256"] or token_ids != strict["prompt_token_ids"]:
            raise RuntimeError(f"STAGE_B3_FROZEN_TOKEN_IDS_MISMATCH: {logical_unit}")
        if text_sha256(raw_prompt) != strict["prompt_text_sha256"]:
            raise RuntimeError(f"STAGE_B3_FROZEN_PROMPT_HASH_MISMATCH: {logical_unit}")
        rendered, _ = decoder.decode_with_byte_spans(token_ids)
        annotation = annotate_frozen_prompt(
            decoder, token_ids, rendered, raw_prompt, strict["task"], strict["prompt_method"]
        )
        validate_annotation(annotation)
        annotation.update({
            "evidence_source": "STAGE_B3_FOUR_METHOD_SANITY_ONLY",
            "sample_id": str(strict["sample_id"]),
            "logical_unit_id": logical_unit,
        })
        annotation_handle.write(json.dumps(annotation, sort_keys=True) + "\n")
        annotations[logical_unit] = annotation
        tokens_by_context[logical_unit] = token_ids
        strict_by_context[logical_unit] = strict
        ambiguous += annotation["boundary_ambiguous_token_count"]
        normalization_differences += int(annotation["tokenizer_normalization_difference"])

    rows = []
    seen = defaultdict(int)
    for record in records:
        if record["policy"] not in POLICIES:
            continue
        logical_unit = record["logical_unit_id"]
        token_ids = tokens_by_context[logical_unit]
        trace = load_trace(Path(record["trace_path"]))
        if trace.get("prompt_token_ids") != token_ids:
            raise RuntimeError(f"STAGE_B3_TRACE_TOKEN_IDS_MISMATCH: {record['execution_key']}")
        budget = int(record["kv_budget"])
        triggered = record.get("policy_checks", {}).get("compression_triggered")
        if not isinstance(triggered, bool):
            raise RuntimeError(f"STAGE_B3_COMPRESSION_TRIGGER_MISSING_OR_NONBOOLEAN: {record['execution_key']}")
        prefill_compressed = len(token_ids) > budget
        layouts, extra = prompt_end_layouts(trace, record["policy"], len(token_ids), budget)
        strict = strict_by_context[logical_unit]
        metric_delta = metric_preservation_delta(strict, record)
        prediction_agreement = record.get("parsed_prediction") == strict.get("parsed_prediction")
        common = {
            "evidence_source": "STAGE_B3_FOUR_METHOD_SANITY_ONLY",
            "task": record["task"],
            "prompt_method": record["prompt_method"],
            "sample_id": str(record["sample_id"]),
            "record_id": record["execution_key"],
            "policy": record["policy"],
            "kv_budget": budget,
            "prompt_token_count": len(token_ids),
            "compression_triggered": triggered,
            "prefill_compressed": prefill_compressed,
            "compression_phase": "PREFILL_OR_LATER" if prefill_compressed else ("DECODE_ONLY" if triggered else "NO_COMPRESSION"),
            "compression_stratum": "ACTUALLY_COMPRESSED" if triggered else "NO_COMPRESSION",
            "prediction_exact_match_to_strict_full": prediction_agreement,
            "generated_token_exact_match_to_strict_full": record["strict_full_generated_token_exact_match"],
            "metric_contribution": record["metric_contribution"],
            "strict_full_metric_contribution": strict["metric_contribution"],
            "metric_preservation_delta": metric_delta,
            "prediction_validity_status": record["prediction_validity_status"],
            "parser_execution_error": bool(record.get("parser_error")),
        }
        for region_row in region_retention_rows(
            annotations[logical_unit]["region_weights"], layouts, len(token_ids), extra.get("sink_positions"), extra.get("recent_positions")
        ):
            rows.append({**common, **region_row})
        seen[(record["task"], record["prompt_method"], record["policy"])] += 1
    expected = {(task, method, policy) for task in TASKS for method in B3_METHODS for policy in POLICIES}
    if set(seen) != expected or any(value != 3 for value in seen.values()):
        raise RuntimeError("STAGE_B3_FOUR_METHOD_COVERAGE_MISMATCH")
    return rows, {
        "stage_b3_sanity_status": "PASS_SANITY_ONLY",
        "stage_b3_record_count": len(records),
        "stage_b3_context_count": len(contexts),
        "stage_b3_compressed_policy_record_count": 120,
        "stage_b3_annotation_count": len(annotations),
        "stage_b3_boundary_ambiguous_token_count": ambiguous,
        "stage_b3_explicit_nfc_normalization_prompt_count": normalization_differences,
    }


def aggregate(rows: list[dict], keys: tuple[str, ...], metrics: tuple[str, ...]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    output = []
    for key, group in sorted(groups.items()):
        result = {**dict(zip(keys, key)), "context_count": len(group)}
        for metric in metrics:
            values = [float(row[metric]) for row in group if row.get(metric) is not None]
            result[f"mean_{metric}"] = mean(values) if values else None
        output.append(result)
    return output


def write_tables(output_root: Path, formal_rows: list[dict], b3_rows: list[dict]) -> dict:
    tables = output_root / "tables"
    write_jsonl(tables / "formal_region_retention_context_rows.jsonl", formal_rows)
    matrix_keys = ("compression_stratum", "task", "prompt_method", "policy", "kv_budget", "region")
    metrics = (
        "region_token_count",
        "region_retained_count",
        "region_retention_ratio",
        "overall_retention_ratio",
        "region_retention_enrichment",
        "token_union_retention_ratio",
        "token_intersection_retention_ratio",
        "region_mean_layout_coverage",
        "region_sink_count",
        "region_recent_count",
        "region_mean_normalized_position",
    )
    matrix = aggregate(formal_rows, matrix_keys, metrics)
    write_csv(tables / "region_retention_matrix.csv", matrix)
    write_json(tables / "region_retention_matrix.json", matrix)
    enrichment = [
        {key: row[key] for key in (*matrix_keys, "context_count", "mean_region_retention_enrichment", "mean_region_mean_normalized_position")}
        for row in matrix
    ]
    write_csv(tables / "region_retention_enrichment_matrix.csv", enrichment)
    write_json(tables / "region_retention_enrichment_matrix.json", enrichment)

    quality = quality_association_table(formal_rows)
    invalid = invalid_comparison_table(formal_rows)
    paired = paired_policy_difference_table(formal_rows)
    write_csv(tables / "actually_compressed_quality_association.csv", quality)
    write_json(tables / "actually_compressed_quality_association.json", quality)
    write_csv(tables / "valid_vs_invalid_region_retention.csv", invalid)
    write_json(tables / "valid_vs_invalid_region_retention.json", invalid)
    write_csv(tables / "h2o_vs_streaming_region_difference.csv", paired)
    write_json(tables / "h2o_vs_streaming_region_difference.json", paired)

    topology = []
    primary_matrix = [row for row in matrix if row["compression_stratum"] == "ACTUALLY_COMPRESSED"]
    for row in primary_matrix:
        topology.append({**TASK_SIGNATURES[row["task"]], **row, "analysis_descriptor_only": True})
    write_csv(tables / "task_signature_observed_kv_topology.csv", topology)
    write_json(tables / "task_signature_observed_kv_topology.json", topology)
    signatures = task_signature_rows()
    write_csv(tables / "task_semantic_signatures.csv", signatures)
    write_json(tables / "task_semantic_signatures.json", signatures)

    write_jsonl(tables / "stage_b3_four_method_context_rows.jsonl", b3_rows)
    b3_matrix = aggregate(
        b3_rows,
        ("compression_stratum", "task", "prompt_method", "policy", "kv_budget", "region"),
        ("region_retention_ratio", "region_retention_enrichment", "region_mean_layout_coverage", "metric_preservation_delta"),
    )
    for row in b3_matrix:
        row["evidence_scope"] = "STAGE_B3_FOUR_METHOD_SANITY_ONLY"
    write_csv(tables / "stage_b3_four_method_sanity.csv", b3_matrix)
    write_json(tables / "stage_b3_four_method_sanity.json", b3_matrix)
    return {
        "region_retention_matrix_row_count": len(matrix),
        "quality_association_row_count": len(quality),
        "invalid_comparison_row_count": len(invalid),
        "paired_policy_difference_row_count": len(paired),
        "stage_b3_sanity_row_count": len(b3_matrix),
    }


def write_input_report(output_root: Path, authority: dict, registry: InputRegistry) -> None:
    report = f"""# Stage C.0-A Input Seal Report

```text
INPUT_SEAL_STATUS = PASS
READ_ONLY_INPUT_COUNT = {len(registry.entries)}
FORMAL_RECORD_FILES_VERIFIED = {authority['formal_record_files_verified']}
STAGE_A_V1_FILES_VERIFIED = {authority['stage_a_v1_files_verified']}
STAGE_B1R_INDEXES_VERIFIED = {authority['stage_b1r_indexes_verified']}
STAGE_B3_FILES_VERIFIED = {authority['stage_b3_files_verified']}
LIVE_STAGE_B4_RESULTS_USED = false
```

All primary external hashes were checked before semantic mapping. Formal traces without an
independent per-trace checksum are classified as `PRIMARY_TELEMETRY_REFERENCED_BY_SEALED_RECORD`;
their policy identity and frozen prompt token IDs were checked against sealed records.
"""
    path = output_root / "reports/input_seal_report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")


def main() -> int:
    args = parse_args()
    project_root = args.project_root.resolve()
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    output_root = (args.output_root or project_root / "outputs" / f"stage_c0_a_offline_{stamp}").resolve()
    for name in ("input_seal", "annotations", "tables", "plots", "reports", "manifests"):
        (output_root / name).mkdir(parents=True, exist_ok=True)
    baseline_status_before = git_non_stage_c_status(project_root)
    registry = InputRegistry(project_root)
    registry.register(
        project_root / "project_snapshot_20260729_baseline_to_innovation.md",
        artifact_type="authoritative_project_snapshot",
        source_stage="BASELINE_TO_INNOVATION_HANDOFF",
        authority_level="PRIMARY_PROJECT_AUTHORITY",
    )
    registry.register(
        project_root / "docs/stage_c/stage_c0_read_only_audit.md",
        artifact_type="stage_c0_read_only_audit",
        source_stage="STAGE_C0_AUDIT",
        authority_level="CURRENT_STAGE_AUDIT_AUTHORITY",
    )
    authority = verify_primary_authorities(project_root, registry)
    tokenizer_json = Path("/home/xiaopli2/models/Qwen2.5-7B-Instruct/tokenizer.json")
    registry.register(
        tokenizer_json,
        artifact_type="frozen_tokenizer_bytelevel_vocabulary",
        source_stage="MODEL_LOCAL_SNAPSHOT",
        authority_level="DECODING_TOOL_INPUT",
    )
    decoder = FrozenByteLevelDecoder(tokenizer_json)

    annotation_path = output_root / "annotations/token_region_annotations.jsonl.gz"
    with gzip.open(annotation_path, "wt", encoding="utf-8") as annotation_handle:
        formal_rows, formal_summary = formal_population(authority, registry, decoder, annotation_handle)
        if args.skip_b3:
            b3_rows, b3_summary = [], {"stage_b3_sanity_status": "SKIPPED_TEST_ONLY"}
        else:
            b3_rows, b3_summary = b3_population(authority, registry, decoder, annotation_handle)

    table_summary = write_tables(output_root, formal_rows, b3_rows)
    baseline_status_after = git_non_stage_c_status(project_root)
    if baseline_status_before != baseline_status_after:
        raise RuntimeError("BASELINE_NON_STAGE_C_WORKTREE_CHANGED_DURING_ANALYSIS")
    summary = {
        "stage_c0_a_status": "ANALYSIS_COMPLETE_PENDING_SCIENTIFIC_VERDICT",
        "input_seal_status": "PASS",
        "region_mapping_status": "PASS",
        **formal_summary,
        **b3_summary,
        **table_summary,
        "region_annotation_coverage": 1.0,
        "boundary_ambiguous_token_count": formal_summary["formal_boundary_ambiguous_token_count"] + b3_summary.get("stage_b3_boundary_ambiguous_token_count", 0),
        "frozen_token_ids_modified": False,
        "frozen_prompts_modified": False,
        "baseline_files_modified": False,
        "gold_used_for_selection": False,
        "prediction_used_for_selection": False,
        "metric_used_for_selection": False,
        "live_stage_b4_results_used": False,
        "gpu_used": False,
        "slurm_submitted": False,
        "stage_c0_b_query_persona_gpu_diagnostic": "NOT_STARTED",
        "stage_c1_method_design": "NOT_STARTED",
        "output_root": str(output_root),
    }
    write_json(output_root / "reports/stage_c0_a_machine_summary.json", summary)
    write_json(output_root / "manifests/protocol_declarations.json", {
        "population_selection": "COMPLETE_PREDECLARED_FORMAL_PILOT_POPULATION",
        "selection_is_gold_blind": True,
        "selection_is_prediction_blind": True,
        "selection_is_metric_blind": True,
        "statistical_unit": "sample_context",
        "primary_stratum": "ACTUALLY_COMPRESSED",
        "control_stratum": "NO_COMPRESSION",
        "secondary_stratum": "ALL_RECORDS",
        "causal_claims_authorized": False,
        "quest_or_qk_analysis_performed": False,
    })
    write_input_report(output_root, authority, registry)
    registry.write(output_root / "input_seal", {
        "created_at": datetime.now().astimezone().isoformat(),
        "project_phase": "STAGE_C_METHOD_INNOVATION",
        "current_stage": "STAGE_C0_A_OFFLINE_EVIDENCE_MINING",
        "output_root": str(output_root),
    })
    write_json(project_root / "outputs/stage_c0_a_latest.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

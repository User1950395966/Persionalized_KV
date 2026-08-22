#!/usr/bin/env python3
"""Validate and analyze the sealed 200-context Stage C0-B B2 diagnostic offline."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np


NEW_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = NEW_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.kv_innovation.analysis.artifact_audit import sha256_file  # noqa: E402
from src.kv_innovation.analysis.stage_c0_b import (  # noqa: E402
    ANCHOR_AGGREGATION_PRIMARY,
    ANCHOR_AGGREGATION_SENSITIVITY_A,
    ANCHOR_AGGREGATION_SENSITIVITY_B,
    QK_PRIMARY_SPACE,
    QK_SENSITIVITY_SPACE,
    cumulative_top_mass,
    effective_page_count,
    effective_page_fraction,
    fixed_layer_blocks,
    gini_coefficient,
    normalized_entropy,
    rank_biased_overlap,
    spearman_rank_correlation,
    top_fraction_jaccard,
)


B2_ROOT = NEW_ROOT / "outputs/stage_c0_b2_20260815_preflight"
PROTOCOL_SHA256 = "bd6286ab38de29a6dc7bed7591eccd6c295502f3d8c2c72b2f14b277602f02bc"
B2_MANIFEST_SHA256 = "a8670ef1f8df7cdb73b3e201c6f429b8f288dd0df910b596e5fbf12185ccb9df"
PARENT_PROTOCOL_SHA256 = "a3f9d6c1fe827669e8321d00bcbfe891b9d23d6231945cdc1f71300e9aa49ab4"
BOOTSTRAP_REPLICATES = 1000
BOOTSTRAP_SEED = 20260816
TASK_FAMILY = {
    "LaMP-1": "LOCALIZED", "LaMP-2": "LOCALIZED", "LaMP-3": "DISTRIBUTED",
    "LaMP-5": "DISTRIBUTED", "LaMP-7": "DISTRIBUTED",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--b2-root", type=Path, default=B2_ROOT)
    parser.add_argument("--output-root", type=Path)
    return parser.parse_args()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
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
                key: json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (list, dict)) else value
                for key, value in row.items()
            })


def mean_or_none(values: list[float | None]) -> float | None:
    usable = [value for value in values if value is not None and math.isfinite(value)]
    return statistics.mean(usable) if usable else None


def sd_or_none(values: list[float | None]) -> float | None:
    usable = [value for value in values if value is not None and math.isfinite(value)]
    return statistics.stdev(usable) if len(usable) > 1 else 0.0 if usable else None


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("EMPTY_PERCENTILE_INPUT")
    index = (len(ordered) - 1) * fraction
    low, high = math.floor(index), math.ceil(index)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def bootstrap_cell_weighted_contrast(
    rows: list[dict], *, metric: str, left_filter, right_filter, transform_left=None, transform_right=None,
    label: str,
) -> dict:
    """Bootstrap context units inside cells, then weight all selected cells equally."""
    transform_left = transform_left or (lambda row: float(row[metric]))
    transform_right = transform_right or (lambda row: float(row[metric]))
    left = [row for row in rows if left_filter(row)]
    right = [row for row in rows if right_filter(row)]
    if not left or not right:
        raise RuntimeError(f"EMPTY_BOOTSTRAP_ARM: {label}/{metric}")
    def cells(values):
        grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for row in values:
            grouped[(row["task"], row["method"])].append(row)
        if any(len(members) != 20 for members in grouped.values()):
            raise RuntimeError(f"NONPREREGISTERED_CELL_SIZE: {label}/{metric}")
        return grouped
    left_cells, right_cells = cells(left), cells(right)
    observed = (
        statistics.mean(statistics.mean(transform_left(row) for row in members) for members in left_cells.values())
        - statistics.mean(statistics.mean(transform_right(row) for row in members) for members in right_cells.values())
    )
    rng = np.random.default_rng(BOOTSTRAP_SEED + sum(ord(char) for char in f"{label}/{metric}"))
    replicates = []
    for _ in range(BOOTSTRAP_REPLICATES):
        left_mean = statistics.mean(
            statistics.mean(transform_left(members[index]) for index in rng.integers(0, len(members), len(members)))
            for members in left_cells.values()
        )
        right_mean = statistics.mean(
            statistics.mean(transform_right(members[index]) for index in rng.integers(0, len(members), len(members)))
            for members in right_cells.values()
        )
        replicates.append(left_mean - right_mean)
    return {
        "label": label, "metric": metric, "estimate": observed,
        "ci95_low": percentile(replicates, 0.025), "ci95_high": percentile(replicates, 0.975),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES, "bootstrap_seed_rule": "fixed_base_seed_plus_label_metric",
        "left_context_count": len(left), "right_context_count": len(right),
        "left_cell_count": len(left_cells), "right_cell_count": len(right_cells),
        "cell_weighting": "equal",
    }


def paired_bootstrap_cell_weighted(rows: list[dict], *, metric: str, label: str) -> dict:
    """Bootstrap paired context differences within each task-method cell."""
    cells: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        cells[(row["task"], row["method"])].append(row)
    if not cells or any(len(members) != 20 for members in cells.values()):
        raise RuntimeError(f"NONPREREGISTERED_PAIRED_CELL_SIZE: {label}/{metric}")
    def value(row):
        return float(row[f"left_{metric}"]) - float(row[f"right_{metric}"])
    observed = statistics.mean(statistics.mean(value(row) for row in members) for members in cells.values())
    rng = np.random.default_rng(BOOTSTRAP_SEED + sum(ord(char) for char in f"paired/{label}/{metric}"))
    replicates = []
    for _ in range(BOOTSTRAP_REPLICATES):
        replicate = statistics.mean(
            statistics.mean(value(members[index]) for index in rng.integers(0, len(members), len(members)))
            for members in cells.values()
        )
        replicates.append(replicate)
    return {
        "label": label, "metric": metric, "estimate": observed,
        "ci95_low": percentile(replicates, 0.025), "ci95_high": percentile(replicates, 0.975),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES, "bootstrap_seed_rule": "fixed_base_seed_plus_label_metric",
        "context_count": len(rows), "cell_count": len(cells), "cell_weighting": "equal",
    }


def distribution_from_record(record: dict, *, space: str, page_size: int, aggregation: str, variant: str, layer_block: str):
    block = {"global": list(range(28)), **fixed_layer_blocks(28)}[layer_block]
    metadata = record["diagnostic_array_index"]["criticality_arrays"]
    matching = [
        row for row in metadata
        if row["qk_representation_space"] == space
        and row["page_size"] == page_size
        and row["anchor_aggregation"] == aggregation
        and row["anchor_variant"] == variant
    ]
    if len(matching) != 4 or {int(row["kv_head"]) for row in matching} != {0, 1, 2, 3}:
        raise RuntimeError(f"CRITICALITY_VARIANT_COVERAGE_FAILURE: {record['context_id']}: {space}/{page_size}/{aggregation}/{variant}")
    path = Path(record["array_path"])
    with np.load(path) as arrays:
        per_kv = []
        for row in sorted(matching, key=lambda item: int(item["kv_head"])):
            values = arrays[row["mass_array_name"]]
            if tuple(values.shape) != (28, int(record["page_metadata"][str(page_size)].__len__())):
                raise RuntimeError(f"CRITICALITY_ARRAY_SHAPE_MISMATCH: {record['context_id']}")
            if not np.isfinite(values).all() or (values < 0).any() or np.max(np.abs(values.sum(axis=1) - 1.0)) > 1e-5:
                raise RuntimeError(f"CRITICALITY_MASS_INTEGRITY_FAILURE: {record['context_id']}")
            per_kv.append(values[block, :])
    result = np.mean(np.stack(per_kv, axis=0), axis=(0, 1)).astype(np.float64)
    if not np.isfinite(result).all() or (result < 0).any() or result.sum() <= 0:
        raise RuntimeError(f"GLOBAL_MASS_AGGREGATION_FAILURE: {record['context_id']}")
    return result / result.sum()


def personalization_distribution(record: dict, *, space: str, page_size: int, aggregation: str, layer_block: str):
    anchors = record["anchor_token_indices"]
    history = distribution_from_record(
        record, space=space, page_size=page_size, aggregation=aggregation,
        variant="HISTORY_ANCHOR", layer_block=layer_block,
    )
    if "PROFILE_ANCHOR" not in anchors:
        return history, "HISTORY_ONLY_RAG"
    profile = distribution_from_record(
        record, space=space, page_size=page_size, aggregation=aggregation,
        variant="PROFILE_ANCHOR", layer_block=layer_block,
    )
    composite = (profile + history) / 2
    return composite / composite.sum(), "ARITHMETIC_MEAN_PROFILE_HISTORY_PAG"


def distribution_metrics(mass: np.ndarray) -> dict:
    values = mass.tolist()
    return {
        "normalized_entropy": normalized_entropy(values),
        "effective_page_count": effective_page_count(values),
        "effective_page_fraction": effective_page_fraction(values),
        "gini": gini_coefficient(values),
        "top_5pct_mass": cumulative_top_mass(values, 0.05),
        "top_10pct_mass": cumulative_top_mass(values, 0.10),
        "top_20pct_mass": cumulative_top_mass(values, 0.20),
    }


def h2_metrics(query: np.ndarray, personalization: np.ndarray) -> dict:
    return {
        "top_5pct_jaccard": top_fraction_jaccard(query.tolist(), personalization.tolist(), 0.05),
        "top_10pct_jaccard": top_fraction_jaccard(query.tolist(), personalization.tolist(), 0.10),
        "top_20pct_jaccard": top_fraction_jaccard(query.tolist(), personalization.tolist(), 0.20),
        "spearman_rank_correlation": spearman_rank_correlation(query.tolist(), personalization.tolist()),
        "rank_biased_overlap_p_0_9": rank_biased_overlap(query.tolist(), personalization.tolist(), persistence=0.9),
    }


def summary(rows: list[dict], group_keys: tuple[str, ...], metric_keys: tuple[str, ...]) -> list[dict]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in group_keys)].append(row)
    output = []
    for identity, members in sorted(grouped.items()):
        result = {key: value for key, value in zip(group_keys, identity)}
        result["context_count"] = len(members)
        for metric in metric_keys:
            values = [row.get(metric) for row in members]
            result[f"{metric}_mean"] = mean_or_none(values)
            result[f"{metric}_sd"] = sd_or_none(values)
            usable = [value for value in values if value is not None and math.isfinite(value)]
            result[f"{metric}_min"] = min(usable) if usable else None
            result[f"{metric}_max"] = max(usable) if usable else None
        output.append(result)
    return output


def validate_run(root: Path, contexts: list[dict]) -> tuple[list[dict], dict]:
    completion = read_json(root / "reports/runtime_completion.json")
    gate = read_json(root / "reports/hook_equivalence_gate.json")
    submission = read_json(root / "submission/submission_manifest.json")
    if (
        completion.get("CONTEXT_COUNT") != 200
        or completion.get("HOOK_EQUIVALENCE_10_OF_10") != "PASS"
        or completion.get("GENERATION") is not False
        or completion.get("NEW_PREDICTIONS") is not False
        or gate.get("HOOK_EQUIVALENCE_10_OF_10") != "PASS"
        or len(gate.get("context_ids", [])) != 10
        or submission.get("stage") != "C0-B2"
    ):
        raise RuntimeError("B2_RUNTIME_COMPLETION_CONTRACT_FAILURE")
    records = []
    expected_ids = {row["context_id"] for row in contexts}
    paths = sorted((root / "records").glob("*.json"))
    if len(paths) != 200:
        raise RuntimeError("B2_RECORD_COUNT_MISMATCH")
    for path in paths:
        record = read_json(path)
        if (
            record.get("status") != "COMPLETE"
            or record.get("protocol_v1_1_sha256") != PROTOCOL_SHA256
            or record.get("parent_protocol_sha256") != PARENT_PROTOCOL_SHA256
            or not Path(record["array_path"]).is_file()
            or sha256_file(Path(record["array_path"])) != record["array_sha256"]
        ):
            raise RuntimeError(f"B2_RECORD_INTEGRITY_FAILURE: {path}")
        if record["context_id"] not in expected_ids:
            raise RuntimeError(f"UNEXPECTED_B2_CONTEXT: {record['context_id']}")
        if record["diagnostic_array_index"].get("layer_count") != 28:
            raise RuntimeError(f"LAYER_COUNT_MISMATCH: {record['context_id']}")
        if record["hook_equivalence"]["required"] and record["hook_equivalence"]["status"] != "PASS":
            raise RuntimeError(f"HOOK_EQUIVALENCE_FAILURE: {record['context_id']}")
        records.append(record)
    if {record["context_id"] for record in records} != expected_ids:
        raise RuntimeError("B2_CONTEXT_IDENTITY_MISMATCH")
    report = {
        "B2_OUTPUT_VALIDATION_STATUS": "PASS",
        "job_id": submission["slurm_job_id"],
        "context_count": len(records),
        "record_count": len(records),
        "npz_hash_verified_count": len(records),
        "hook_equivalence_10_of_10": gate["HOOK_EQUIVALENCE_10_OF_10"],
        "generation": False,
        "new_predictions": False,
        "protocol_v1_1_sha256": PROTOCOL_SHA256,
    }
    return records, report


def matched_h2_rows(record: dict) -> list[dict]:
    output = []
    pairs = record["matched_anchor_token_indices"]
    for pair in pairs:
        if pair["comparison_status"] != "APPLICABLE":
            continue
        left, right = pair["anchor_a"], pair["anchor_b"]
        if left != "CURRENT_QUERY_ANCHOR" or right not in {"PROFILE_ANCHOR", "HISTORY_ANCHOR"}:
            continue
        pair_id = f"{left}__VS__{right}"
        query_variant = f"{left}__MATCHED__{pair_id}__A"
        other_variant = f"{right}__MATCHED__{pair_id}__B"
        query = distribution_from_record(
            record, space=QK_PRIMARY_SPACE, page_size=16, aggregation=ANCHOR_AGGREGATION_SENSITIVITY_B,
            variant=query_variant, layer_block="global",
        )
        other = distribution_from_record(
            record, space=QK_PRIMARY_SPACE, page_size=16, aggregation=ANCHOR_AGGREGATION_SENSITIVITY_B,
            variant=other_variant, layer_block="global",
        )
        output.append({
            "context_id": record["context_id"], "task": record["task"], "method": record["method"],
            "sample_id": record["sample_id"], "comparison": f"CURRENT_QUERY_VS_{right.removesuffix('_ANCHOR')}",
            "matched_token_count": pair["matched_token_count"], "page_count": len(query),
            **h2_metrics(query, other),
        })
    return output


def main() -> int:
    args = parse_args()
    root = args.b2_root.resolve()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output = (args.output_root or NEW_ROOT / f"outputs/stage_c0_b2_analysis_{timestamp}").resolve()
    if output.exists():
        raise RuntimeError("ANALYSIS_OUTPUT_ROOT_ALREADY_EXISTS")
    manifest_path = root / "manifests/b2_preregistered_context_manifest.jsonl"
    if sha256_file(manifest_path) != B2_MANIFEST_SHA256:
        raise RuntimeError("B2_MANIFEST_SHA256_MISMATCH")
    if sha256_file(root / "protocol/protocol_v1_1.json") != PROTOCOL_SHA256:
        raise RuntimeError("B2_PROTOCOL_SHA256_MISMATCH")
    contexts = read_jsonl(manifest_path)
    if len(contexts) != 200 or len({row["context_id"] for row in contexts}) != 200:
        raise RuntimeError("B2_MANIFEST_IDENTITY_FAILURE")
    records, validation = validate_run(root, contexts)

    h2_primary, h3_primary, h2_sensitivity, h3_sensitivity, matched_rows = [], [], [], [], []
    task_family = TASK_FAMILY
    primary_config = (QK_PRIMARY_SPACE, 16, ANCHOR_AGGREGATION_PRIMARY, "global", "PRIMARY")
    sensitivity_configs = [
        (QK_SENSITIVITY_SPACE, 16, ANCHOR_AGGREGATION_PRIMARY, "global", "PRE_ROPE_POSITION_FREE"),
        (QK_PRIMARY_SPACE, 16, ANCHOR_AGGREGATION_SENSITIVITY_A, "global", "MEAN_OVER_ALL_EXACT"),
        (QK_PRIMARY_SPACE, 32, ANCHOR_AGGREGATION_PRIMARY, "global", "PAGE_SIZE_32"),
        (QK_PRIMARY_SPACE, 64, ANCHOR_AGGREGATION_PRIMARY, "global", "PAGE_SIZE_64"),
        (QK_PRIMARY_SPACE, 16, ANCHOR_AGGREGATION_PRIMARY, "early", "LAYER_EARLY"),
        (QK_PRIMARY_SPACE, 16, ANCHOR_AGGREGATION_PRIMARY, "middle", "LAYER_MIDDLE"),
        (QK_PRIMARY_SPACE, 16, ANCHOR_AGGREGATION_PRIMARY, "late", "LAYER_LATE"),
    ]
    for record in records:
        base = {
            "context_id": record["context_id"], "task": record["task"], "method": record["method"],
            "sample_id": record["sample_id"], "task_family": task_family[record["task"]],
        }
        for space, page_size, aggregation, block, label in [primary_config, *sensitivity_configs]:
            query = distribution_from_record(
                record, space=space, page_size=page_size, aggregation=aggregation,
                variant="CURRENT_QUERY_ANCHOR", layer_block=block,
            )
            personalization, composite_rule = personalization_distribution(
                record, space=space, page_size=page_size, aggregation=aggregation, layer_block=block,
            )
            h2_row = {
                **base, "analysis_config": label, "qk_representation_space": space, "page_size": page_size,
                "anchor_aggregation": aggregation, "layer_block": block, "page_count": len(query),
                "personalization_composite_rule": composite_rule,
                "current_query_exact_token_count": len(record["anchor_token_indices"]["CURRENT_QUERY_ANCHOR"]),
                "history_exact_token_count": len(record["anchor_token_indices"]["HISTORY_ANCHOR"]),
                "profile_exact_token_count": len(record["anchor_token_indices"].get("PROFILE_ANCHOR", [])),
                **h2_metrics(query, personalization),
            }
            h3_rows = [
                {**base, "analysis_config": label, "anchor": "CURRENT_QUERY_ANCHOR", "qk_representation_space": space,
                 "page_size": page_size, "anchor_aggregation": aggregation, "layer_block": block, "page_count": len(query),
                 **distribution_metrics(query)},
                {**base, "analysis_config": label, "anchor": "PERSONALIZATION_COMPOSITE", "qk_representation_space": space,
                 "page_size": page_size, "anchor_aggregation": aggregation, "layer_block": block, "page_count": len(personalization),
                 **distribution_metrics(personalization)},
            ]
            if label == "PRIMARY":
                h2_primary.append(h2_row)
                h3_primary.extend(h3_rows)
            else:
                h2_sensitivity.append(h2_row)
                h3_sensitivity.extend(h3_rows)
        matched_rows.extend(matched_h2_rows(record))

    h2_metrics_names = ("top_10pct_jaccard", "spearman_rank_correlation", "top_5pct_jaccard", "top_20pct_jaccard", "rank_biased_overlap_p_0_9")
    h3_metrics_names = ("normalized_entropy", "effective_page_fraction", "effective_page_count", "gini", "top_10pct_mass")
    h2_summary = summary(h2_primary, ("task", "method", "task_family"), h2_metrics_names)
    h2_family_summary = summary(h2_primary, ("task_family",), h2_metrics_names)
    h3_summary = summary(h3_primary, ("task", "method", "task_family", "anchor"), h3_metrics_names)
    h3_family_summary = summary(h3_primary, ("task_family", "anchor"), h3_metrics_names)
    matched_summary = summary(matched_rows, ("task", "method", "comparison"), h2_metrics_names) if matched_rows else []

    # Confirmatory contrasts are computed only from frozen primary/sensitivity
    # rows, with context resampling inside each task-method cell.
    q1_profile = {row["context_id"]: row for row in matched_rows if row["comparison"] == "CURRENT_QUERY_VS_PROFILE"}
    q1_history = {row["context_id"]: row for row in matched_rows if row["comparison"] == "CURRENT_QUERY_VS_HISTORY" and row["method"] == "proper_style_pag"}
    if set(q1_profile) != set(q1_history) or len(q1_profile) != 100:
        raise RuntimeError("Q1_PROFILE_HISTORY_PAIRED_CONTEXT_MISMATCH")
    q1_rows = []
    for metric in ("top_10pct_jaccard", "spearman_rank_correlation"):
        paired = [{
            "task": q1_profile[context_id]["task"], "method": q1_profile[context_id]["method"],
            "left_" + metric: q1_profile[context_id][metric],
            "right_" + metric: q1_history[context_id][metric],
        } for context_id in sorted(q1_profile)]
        q1_rows.append(paired_bootstrap_cell_weighted(
            paired, metric=metric, label="Q1_PROFILE_MINUS_HISTORY_ALIGNMENT",
        ))

    layer_rows = {row["analysis_config"]: row for row in h2_sensitivity}
    q2_rows = []
    for metric in ("top_10pct_jaccard", "spearman_rank_correlation"):
        # Pair the same contexts across frozen early and late sensitivity rows.
        early = {(r["context_id"]): r for r in h2_sensitivity if r["analysis_config"] == "LAYER_EARLY"}
        late = {(r["context_id"]): r for r in h2_sensitivity if r["analysis_config"] == "LAYER_LATE"}
        paired = []
        for context_id in sorted(set(early) & set(late)):
            paired.append({
                "task": early[context_id]["task"], "method": early[context_id]["method"],
                "left_" + metric: early[context_id][metric], "right_" + metric: late[context_id][metric],
            })
        q2_rows.append(paired_bootstrap_cell_weighted(
            paired, metric=metric, label="Q2_EARLY_MINUS_LATE_ALIGNMENT",
        ))

    q3_rows = []
    post_rows = {row["context_id"]: row for row in h2_primary}
    pre_rows = {row["context_id"]: row for row in h2_sensitivity if row["analysis_config"] == "PRE_ROPE_POSITION_FREE"}
    if set(post_rows) != set(pre_rows) or len(post_rows) != 200:
        raise RuntimeError("Q3_PRE_POST_PAIRED_CONTEXT_MISMATCH")
    for metric in ("top_10pct_jaccard", "spearman_rank_correlation"):
        paired = [{
            "task": pre_rows[context_id]["task"], "method": pre_rows[context_id]["method"],
            "left_" + metric: pre_rows[context_id][metric],
            "right_" + metric: post_rows[context_id][metric],
        } for context_id in sorted(pre_rows)]
        q3_rows.append(paired_bootstrap_cell_weighted(
            paired, metric=metric, label="Q3_PRE_ROPE_MINUS_POST_ROPE_ALIGNMENT",
        ))

    h3_query_primary = [row for row in h3_primary if row["anchor"] == "CURRENT_QUERY_ANCHOR"]
    h3_personal_primary = [row for row in h3_primary if row["anchor"] == "PERSONALIZATION_COMPOSITE"]
    q4_rows = []
    for metric in ("normalized_entropy", "effective_page_fraction"):
        q4_rows.append(bootstrap_cell_weighted_contrast(
            h3_query_primary, metric=metric,
            left_filter=lambda row: row["task_family"] == "DISTRIBUTED",
            right_filter=lambda row: row["task_family"] == "LOCALIZED",
            label="Q4_QUERY_DISTRIBUTED_MINUS_LOCALIZED",
        ))
        q4_rows.append(bootstrap_cell_weighted_contrast(
            h3_personal_primary, metric=metric,
            left_filter=lambda row: row["task_family"] == "DISTRIBUTED",
            right_filter=lambda row: row["task_family"] == "LOCALIZED",
            label="Q4_PERSONALIZATION_DISTRIBUTED_MINUS_LOCALIZED",
        ))

    contrasts = {"Q1": q1_rows, "Q2": q2_rows, "Q3": q3_rows, "Q4": q4_rows}
    # Verdicts use the preregistered endpoint direction and CI stability, not
    # an effect-size threshold tuned to B1. A one-endpoint Q1 replication is
    # reported as partial rather than silently discarded.
    q1_supported_count = sum(row["estimate"] < 0 and row["ci95_high"] < 0 for row in q1_rows)
    q1_supported = q1_supported_count == len(q1_rows)
    q2_supported = all(row["estimate"] > 0 and row["ci95_low"] > 0 for row in q2_rows)
    q3_supported = all(row["estimate"] < 0 and row["ci95_high"] < 0 for row in q3_rows)
    q4_supported_count = sum(row["estimate"] > 0 and row["ci95_low"] > 0 for row in q4_rows)
    q4_supported = q4_supported_count == len(q4_rows)
    h2_verdict = "SUPPORTED" if q1_supported and q2_supported and q3_supported else "PARTIALLY_SUPPORTED" if any((q1_supported_count, q2_supported, q3_supported)) else "NOT_SUPPORTED"
    h3_verdict = "SUPPORTED" if q4_supported else "PARTIALLY_SUPPORTED" if q4_supported_count else "NOT_SUPPORTED"

    output.mkdir(parents=True)
    tables = output / "tables"
    artifacts = {
        "b2_validation.json": validation,
        "h2_primary_context.json": h2_primary,
        "h2_primary_summary.json": h2_summary,
        "h2_primary_family_summary.json": h2_family_summary,
        "h3_primary_context.json": h3_primary,
        "h3_primary_summary.json": h3_summary,
        "h3_primary_family_summary.json": h3_family_summary,
        "h2_sensitivity_context.json": h2_sensitivity,
        "h3_sensitivity_context.json": h3_sensitivity,
        "h2_matched_anchor_length_control.json": matched_rows,
        "h2_matched_anchor_length_control_summary.json": matched_summary,
        "confirmatory_contrasts.json": contrasts,
        "confirmatory_verdicts.json": {"H2": h2_verdict, "H3": h3_verdict},
    }
    for filename, content in artifacts.items():
        write_json(tables / filename, content)
    for filename, content in artifacts.items():
        if filename.endswith(".json") and isinstance(content, list):
            write_csv(tables / filename.replace(".json", ".csv"), content)

    h2_overall = summary(h2_primary, tuple(), h2_metrics_names)[0]
    h3_query_overall = summary([row for row in h3_primary if row["anchor"] == "CURRENT_QUERY_ANCHOR"], tuple(), h3_metrics_names)[0]
    h3_personal_overall = summary([row for row in h3_primary if row["anchor"] == "PERSONALIZATION_COMPOSITE"], tuple(), h3_metrics_names)[0]
    report = f"""# Stage C0-B B2 Offline Analysis

STATUS = COMPLETE_CONFIRMATORY_DIAGNOSTIC

Job {validation['job_id']} completed all 200 preregistered B2 contexts. The 10-context hook equivalence gate passed. Every record and NPZ artifact passed hash, layer, coverage, finite-mass, nonnegative-mass, and per-layer mass-normalization validation.

## Scope

This is the preregistered B2 confirmatory diagnostic. It remains non-causal: it may establish representation-ranking differences but cannot establish KV retention utility. No generation, prediction, gold label, metric, invalidity, or Stage B.4 live result was used.

## Primary H2 Descriptives

Primary = post-RoPE shared-boundary, page size 16, max over all exact anchor tokens, global 28-layer aggregation.

- Contexts: {h2_overall['context_count']}
- Mean Top-10% Jaccard: {h2_overall['top_10pct_jaccard_mean']:.6f}
- Mean Spearman: {h2_overall['spearman_rank_correlation_mean']:.6f}

## Primary H3 Descriptives

- Current-query mean normalized entropy: {h3_query_overall['normalized_entropy_mean']:.6f}
- Current-query mean effective page fraction: {h3_query_overall['effective_page_fraction_mean']:.6f}
- Personalization mean normalized entropy: {h3_personal_overall['normalized_entropy_mean']:.6f}
- Personalization mean effective page fraction: {h3_personal_overall['effective_page_fraction_mean']:.6f}

## Confirmatory Questions

The following contrasts use context-level bootstrap resampling within each
task-method cell (`{BOOTSTRAP_REPLICATES}` replicates, equal cell weighting).
They are descriptive confirmation of the preregistered ranking/dispersion
diagnostic and are not causal retention tests.

- Q1 Query-Profile minus Query-History alignment: Top-10% Jaccard = {q1_rows[0]['estimate']:.6f} (95% CI {q1_rows[0]['ci95_low']:.6f}, {q1_rows[0]['ci95_high']:.6f}); Spearman = {q1_rows[1]['estimate']:.6f} (95% CI {q1_rows[1]['ci95_low']:.6f}, {q1_rows[1]['ci95_high']:.6f}). Negative values support greater Query-Profile divergence.
- Q2 Early minus Late alignment: Top-10% Jaccard = {q2_rows[0]['estimate']:.6f} (95% CI {q2_rows[0]['ci95_low']:.6f}, {q2_rows[0]['ci95_high']:.6f}); Spearman = {q2_rows[1]['estimate']:.6f} (95% CI {q2_rows[1]['ci95_low']:.6f}, {q2_rows[1]['ci95_high']:.6f}). Positive values support decreasing alignment with depth.
- Q3 PRE-RoPE minus POST-RoPE alignment: Top-10% Jaccard = {q3_rows[0]['estimate']:.6f} (95% CI {q3_rows[0]['ci95_low']:.6f}, {q3_rows[0]['ci95_high']:.6f}); Spearman = {q3_rows[1]['estimate']:.6f} (95% CI {q3_rows[1]['ci95_low']:.6f}, {q3_rows[1]['ci95_high']:.6f}). Negative values support greater position-free divergence.
- Q4 distributed minus localized entropy/effective-fraction contrasts are retained in `tables/confirmatory_contrasts.json`.

## Formal Labels

- H2 = **{h2_verdict}**
- H3 = **{h3_verdict}**

These labels apply only to the preregistered C0-B diagnostic. They do not
justify a layer-specific retention policy, a binary concentration/coverage
router, or a claim about causal personalization utility.

Task/method, task-family, pre-RoPE, mean-anchor, matched-anchor-length, page-size, and predetermined layer-block sensitivity tables are retained as structured artifacts. Interpretation must follow `docs/stage_c/stage_c0_b_interpretation_contract.md`.
"""
    (output / "reports").mkdir()
    (output / "reports/stage_c0_b_b2_analysis.md").write_text(report, encoding="utf-8")
    write_json(output / "analysis_protocol.json", {
        "status": "COMPLETE_CONFIRMATORY_DIAGNOSTIC", "b2_job_id": validation["job_id"], "b2_root": str(root),
        "protocol_v1_1_sha256": PROTOCOL_SHA256, "parent_protocol_sha256": PARENT_PROTOCOL_SHA256,
        "b2_manifest_sha256": B2_MANIFEST_SHA256, "primary_configuration": {
            "qk_representation_space": QK_PRIMARY_SPACE, "page_size": 16,
            "anchor_aggregation": ANCHOR_AGGREGATION_PRIMARY, "layer_block": "global",
        },
        "h2_primary_endpoints": ["Top-10% Jaccard", "Spearman rank correlation"],
        "h3_primary_endpoints": ["normalized entropy", "effective page fraction"],
        "claim_boundary": "ANCHOR_CONDITIONED_PAGE_CRITICALITY_ONLY_NONCAUSAL",
        "generation": False, "new_predictions": False, "gold_used": False, "metric_used": False,
        "live_stage_b4_results_used": False,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES, "bootstrap_seed": BOOTSTRAP_SEED,
        "confirmatory_questions": ["Q1_PROFILE_COMPLEMENT", "Q2_LAYER_DEPENDENCE", "Q3_POSITION_SENSITIVITY", "Q4_H3_EFFECT_SIZE"],
        "formal_verdicts": {"H2": h2_verdict, "H3": h3_verdict},
    })
    seal = {
        "analysis_protocol_sha256": sha256_file(output / "analysis_protocol.json"),
        "b2_validation_sha256": sha256_file(tables / "b2_validation.json"),
        "h2_primary_context_sha256": sha256_file(tables / "h2_primary_context.json"),
        "h3_primary_context_sha256": sha256_file(tables / "h3_primary_context.json"),
        "confirmatory_contrasts_sha256": sha256_file(tables / "confirmatory_contrasts.json"),
        "confirmatory_verdicts_sha256": sha256_file(tables / "confirmatory_verdicts.json"),
        "report_sha256": sha256_file(output / "reports/stage_c0_b_b2_analysis.md"),
        "source_b2_submission_manifest_sha256": sha256_file(root / "submission/submission_manifest.json"),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(output / "analysis_seal.json", seal)
    seal_sha = sha256_file(output / "analysis_seal.json")
    (output / "analysis_seal.sha256").write_text(f"{seal_sha}  analysis_seal.json\n", encoding="utf-8")
    print(json.dumps({
        "B2_OUTPUT_VALIDATION_STATUS": "PASS", "B2_JOB_ID": validation["job_id"], "B2_CONTEXT_COUNT": 200,
        "ANALYSIS_ROOT": str(output), "ANALYSIS_SEAL_SHA256": seal_sha,
        "H2_TOP10_JACCARD_MEAN": h2_overall["top_10pct_jaccard_mean"],
        "H2_SPEARMAN_MEAN": h2_overall["spearman_rank_correlation_mean"],
        "H3_QUERY_ENTROPY_MEAN": h3_query_overall["normalized_entropy_mean"],
        "H3_PERSONAL_ENTROPY_MEAN": h3_personal_overall["normalized_entropy_mean"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

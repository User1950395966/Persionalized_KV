#!/usr/bin/env python3
"""Validate and analyze the sealed 50-context Stage C0-B B1 diagnostic offline."""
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


PROJECT_ROOT = Path(__file__).resolve().parents[2]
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


B1_ROOT = PROJECT_ROOT / "outputs/stage_c0_b_gpu_b1_20260811_122247"
PROTOCOL_SHA256 = "bd6286ab38de29a6dc7bed7591eccd6c295502f3d8c2c72b2f14b277602f02bc"
B1_MANIFEST_SHA256 = "f9a02373f96b58b75848364532d980a6ec922a01d79758b98a42693e005fe633"
PARENT_PROTOCOL_SHA256 = "a3f9d6c1fe827669e8321d00bcbfe891b9d23d6231945cdc1f71300e9aa49ab4"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--b1-root", type=Path, default=B1_ROOT)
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
        completion.get("CONTEXT_COUNT") != 50
        or completion.get("HOOK_EQUIVALENCE_10_OF_10") != "PASS"
        or completion.get("GENERATION") is not False
        or completion.get("NEW_PREDICTIONS") is not False
        or gate.get("HOOK_EQUIVALENCE_10_OF_10") != "PASS"
        or len(gate.get("context_ids", [])) != 10
        or submission.get("slurm_job_id") != "5096"
    ):
        raise RuntimeError("B1_RUNTIME_COMPLETION_CONTRACT_FAILURE")
    records = []
    expected_ids = {row["context_id"] for row in contexts}
    paths = sorted((root / "records").glob("*.json"))
    if len(paths) != 50:
        raise RuntimeError("B1_RECORD_COUNT_MISMATCH")
    for path in paths:
        record = read_json(path)
        if (
            record.get("status") != "COMPLETE"
            or record.get("protocol_v1_1_sha256") != PROTOCOL_SHA256
            or record.get("parent_protocol_sha256") != PARENT_PROTOCOL_SHA256
            or not Path(record["array_path"]).is_file()
            or sha256_file(Path(record["array_path"])) != record["array_sha256"]
        ):
            raise RuntimeError(f"B1_RECORD_INTEGRITY_FAILURE: {path}")
        if record["context_id"] not in expected_ids:
            raise RuntimeError(f"UNEXPECTED_B1_CONTEXT: {record['context_id']}")
        if record["diagnostic_array_index"].get("layer_count") != 28:
            raise RuntimeError(f"LAYER_COUNT_MISMATCH: {record['context_id']}")
        if record["hook_equivalence"]["required"] and record["hook_equivalence"]["status"] != "PASS":
            raise RuntimeError(f"HOOK_EQUIVALENCE_FAILURE: {record['context_id']}")
        records.append(record)
    if {record["context_id"] for record in records} != expected_ids:
        raise RuntimeError("B1_CONTEXT_IDENTITY_MISMATCH")
    report = {
        "B1_OUTPUT_VALIDATION_STATUS": "PASS",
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
    root = args.b1_root.resolve()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output = (args.output_root or PROJECT_ROOT / f"outputs/stage_c0_b_b1_analysis_{timestamp}").resolve()
    if output.exists():
        raise RuntimeError("ANALYSIS_OUTPUT_ROOT_ALREADY_EXISTS")
    manifest_path = root / "manifests/b1_context_manifest.jsonl"
    if sha256_file(manifest_path) != B1_MANIFEST_SHA256:
        raise RuntimeError("B1_MANIFEST_SHA256_MISMATCH")
    if sha256_file(root / "protocol/protocol_v1_1.json") != PROTOCOL_SHA256:
        raise RuntimeError("B1_PROTOCOL_SHA256_MISMATCH")
    contexts = read_jsonl(manifest_path)
    if len(contexts) != 50 or len({row["context_id"] for row in contexts}) != 50:
        raise RuntimeError("B1_MANIFEST_IDENTITY_FAILURE")
    records, validation = validate_run(root, contexts)

    h2_primary, h3_primary, h2_sensitivity, h3_sensitivity, matched_rows = [], [], [], [], []
    task_family = {
        "LaMP-1": "LOCALIZED", "LaMP-2": "LOCALIZED", "LaMP-3": "DISTRIBUTED",
        "LaMP-5": "DISTRIBUTED", "LaMP-7": "DISTRIBUTED",
    }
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

    output.mkdir(parents=True)
    tables = output / "tables"
    artifacts = {
        "b1_validation.json": validation,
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
    }
    for filename, content in artifacts.items():
        write_json(tables / filename, content)
    for filename, content in artifacts.items():
        if filename.endswith(".json") and isinstance(content, list):
            write_csv(tables / filename.replace(".json", ".csv"), content)

    h2_overall = summary(h2_primary, tuple(), h2_metrics_names)[0]
    h3_query_overall = summary([row for row in h3_primary if row["anchor"] == "CURRENT_QUERY_ANCHOR"], tuple(), h3_metrics_names)[0]
    h3_personal_overall = summary([row for row in h3_primary if row["anchor"] == "PERSONALIZATION_COMPOSITE"], tuple(), h3_metrics_names)[0]
    report = f"""# Stage C0-B B1 Offline Analysis

STATUS = COMPLETE_DISCOVERY_ONLY

Job 5096 completed all 50 preregistered B1 contexts. The 10-context hook equivalence gate passed. Every record and NPZ artifact passed hash, layer, coverage, finite-mass, nonnegative-mass, and per-layer mass-normalization validation.

## Scope

This is B1 feasibility/mechanism evidence only. It does not change H2/H3 status and cannot issue confirmatory support claims. No generation, prediction, gold label, metric, invalidity, or Stage B.4 live result was used in this analysis.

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

Task/method, task-family, pre-RoPE, mean-anchor, matched-anchor-length, page-size, and predetermined layer-block sensitivity tables are retained as structured artifacts. Interpretation must follow `docs/stage_c/stage_c0_b_interpretation_contract.md`.
"""
    (output / "reports").mkdir()
    (output / "reports/stage_c0_b_b1_analysis.md").write_text(report, encoding="utf-8")
    write_json(output / "analysis_protocol.json", {
        "status": "COMPLETE_DISCOVERY_ONLY", "b1_job_id": "5096", "b1_root": str(root),
        "protocol_v1_1_sha256": PROTOCOL_SHA256, "parent_protocol_sha256": PARENT_PROTOCOL_SHA256,
        "b1_manifest_sha256": B1_MANIFEST_SHA256, "primary_configuration": {
            "qk_representation_space": QK_PRIMARY_SPACE, "page_size": 16,
            "anchor_aggregation": ANCHOR_AGGREGATION_PRIMARY, "layer_block": "global",
        },
        "h2_primary_endpoints": ["Top-10% Jaccard", "Spearman rank correlation"],
        "h3_primary_endpoints": ["normalized entropy", "effective page fraction"],
        "b1_h2_h3_claim_status": "NOT_CONFIRMATORY",
        "generation": False, "new_predictions": False, "gold_used": False, "metric_used": False,
        "live_stage_b4_results_used": False,
    })
    seal = {
        "analysis_protocol_sha256": sha256_file(output / "analysis_protocol.json"),
        "b1_validation_sha256": sha256_file(tables / "b1_validation.json"),
        "h2_primary_context_sha256": sha256_file(tables / "h2_primary_context.json"),
        "h3_primary_context_sha256": sha256_file(tables / "h3_primary_context.json"),
        "report_sha256": sha256_file(output / "reports/stage_c0_b_b1_analysis.md"),
        "source_b1_submission_seal_sha256": sha256_file(root / "seal/submission_seal.json"),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(output / "analysis_seal.json", seal)
    seal_sha = sha256_file(output / "analysis_seal.json")
    (output / "analysis_seal.sha256").write_text(f"{seal_sha}  analysis_seal.json\n", encoding="utf-8")
    print(json.dumps({
        "B1_OUTPUT_VALIDATION_STATUS": "PASS", "B1_JOB_ID": "5096", "B1_CONTEXT_COUNT": 50,
        "ANALYSIS_ROOT": str(output), "ANALYSIS_SEAL_SHA256": seal_sha,
        "H2_TOP10_JACCARD_MEAN": h2_overall["top_10pct_jaccard_mean"],
        "H2_SPEARMAN_MEAN": h2_overall["spearman_rank_correlation_mean"],
        "H3_QUERY_ENTROPY_MEAN": h3_query_overall["normalized_entropy_mean"],
        "H3_PERSONAL_ENTROPY_MEAN": h3_personal_overall["normalized_entropy_mean"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

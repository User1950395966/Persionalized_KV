#!/usr/bin/env python3
"""Run the Stage C1 offline selection intervention on sealed C0-B2 artifacts.

This is a selection-only analysis.  It never loads prompts, token IDs, gold,
predictions, metrics, or model state.  It consumes only the sealed primary
post-RoPE page masses and page semantic metadata.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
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
if str(NEW_ROOT) not in sys.path:
    sys.path.insert(0, str(NEW_ROOT))

from src.kv_innovation.shared_complement import REGIONS, select_pages  # noqa: E402


B2_ROOT = NEW_ROOT / "outputs/stage_c0_b2_20260815_preflight"
B2_MANIFEST_SHA256 = "a8670ef1f8df7cdb73b3e201c6f429b8f288dd0df910b596e5fbf12185ccb9df"
PROTOCOL_SHA256 = "bd6286ab38de29a6dc7bed7591eccd6c295502f3d8c2c72b2f14b277602f02bc"
PRIMARY_SPACE = "POST_ROPE_SHARED_GENERATION_BOUNDARY"
PRIMARY_AGGREGATION = "MAX_OVER_ALL_EXACT_ANCHOR_TOKENS"
PAGE_SIZE = 16
EXPECTED_CONTEXT_COUNT = 200
POLICIES = (
    "query_only_topk",
    "history_only_topk",
    "profile_only_topk",
    "naive_union_truncated",
    "weak_weighted_score",
    "shared_only",
    "shared_plus_query_complement",
    "shared_plus_persona_complement",
    "full_shared_complement",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--b2-root", type=Path, default=B2_ROOT)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--budget", type=int, default=16)
    return parser.parse_args()


def validate_output_root(path: Path) -> Path:
    path = path.resolve()
    expected_parent = (NEW_ROOT / "outputs").resolve()
    if path.parent != expected_parent or not path.name.startswith("stage_c1_offline_intervention_"):
        raise RuntimeError(f"OUTPUT_ROOT_ISOLATION_FAILURE: {path}")
    if path.exists():
        raise RuntimeError(f"OUTPUT_ROOT_ALREADY_EXISTS: {path}")
    return path


def validate_b2_root(root: Path) -> tuple[list[dict], list[dict], dict]:
    manifest_path = root / "manifests/b2_preregistered_context_manifest.jsonl"
    if sha256_file(manifest_path) != B2_MANIFEST_SHA256:
        raise RuntimeError("B2_MANIFEST_SHA256_MISMATCH")
    contexts = read_jsonl(manifest_path)
    if len(contexts) != EXPECTED_CONTEXT_COUNT or len({row["context_id"] for row in contexts}) != EXPECTED_CONTEXT_COUNT:
        raise RuntimeError("B2_MANIFEST_COUNT_OR_IDENTITY_FAILURE")
    completion = read_json(root / "reports/runtime_completion.json")
    gate = read_json(root / "reports/hook_equivalence_gate.json")
    if (
        completion.get("CONTEXT_COUNT") != EXPECTED_CONTEXT_COUNT
        or completion.get("HOOK_EQUIVALENCE_10_OF_10") != "PASS"
        or completion.get("GENERATION") is not False
        or completion.get("NEW_PREDICTIONS") is not False
        or gate.get("HOOK_EQUIVALENCE_10_OF_10") != "PASS"
        or len(gate.get("context_ids", [])) != 10
    ):
        raise RuntimeError("B2_COMPLETION_GATE_FAILURE")
    records = []
    record_paths = sorted((root / "records").glob("*.json"))
    if len(record_paths) != EXPECTED_CONTEXT_COUNT:
        raise RuntimeError("B2_RECORD_COUNT_MISMATCH")
    expected_ids = {row["context_id"] for row in contexts}
    for path in record_paths:
        record = read_json(path)
        if record.get("context_id") not in expected_ids:
            raise RuntimeError(f"UNEXPECTED_B2_CONTEXT: {path}")
        if record.get("status") != "COMPLETE" or record.get("protocol_v1_1_sha256") != PROTOCOL_SHA256:
            raise RuntimeError(f"B2_RECORD_STATUS_FAILURE: {path}")
        if record.get("generation") is not False or record.get("new_predictions") is not False:
            raise RuntimeError(f"B2_RECORD_LEAKAGE_FLAG_FAILURE: {path}")
        array_path = Path(record["array_path"])
        if not array_path.is_file() or sha256_file(array_path) != record.get("array_sha256"):
            raise RuntimeError(f"B2_NPZ_HASH_FAILURE: {path}")
        if record["diagnostic_array_index"].get("layer_count") != 28:
            raise RuntimeError(f"B2_LAYER_COUNT_FAILURE: {path}")
        records.append(record)
    if {row["context_id"] for row in records} != expected_ids:
        raise RuntimeError("B2_RECORD_IDENTITY_FAILURE")
    return contexts, records, {
        "manifest_sha256": B2_MANIFEST_SHA256,
        "protocol_sha256": PROTOCOL_SHA256,
        "context_count": len(records),
        "record_count": len(records),
        "npz_hash_verified_count": len(records),
        "hook_equivalence_10_of_10": "PASS",
        "generation": False,
        "new_predictions": False,
        "gold_used": False,
    }


def _normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all() or (values < 0).any():
        raise RuntimeError("INVALID_CRITICALITY_VECTOR")
    total = float(values.sum())
    if not math.isfinite(total) or total <= 0:
        raise RuntimeError("ZERO_CRITICALITY_VECTOR")
    return values / total


def primary_distribution(record: dict, variant: str) -> np.ndarray | None:
    page_count = len(record["page_metadata"][str(PAGE_SIZE)])
    entries = [
        row for row in record["diagnostic_array_index"]["criticality_arrays"]
        if row["qk_representation_space"] == PRIMARY_SPACE
        and int(row["page_size"]) == PAGE_SIZE
        and row["anchor_aggregation"] == PRIMARY_AGGREGATION
        and row["anchor_variant"] == variant
    ]
    if not entries:
        return None
    if len(entries) != 4 or {int(row["kv_head"]) for row in entries} != {0, 1, 2, 3}:
        raise RuntimeError(f"PRIMARY_VARIANT_COVERAGE_FAILURE: {record['context_id']}: {variant}")
    per_kv = []
    with np.load(Path(record["array_path"])) as arrays:
        for row in sorted(entries, key=lambda item: int(item["kv_head"])):
            values = np.asarray(arrays[row["mass_array_name"]])
            if values.shape != (28, page_count) or not np.isfinite(values).all() or (values < 0).any():
                raise RuntimeError(f"PRIMARY_MASS_INTEGRITY_FAILURE: {record['context_id']}: {variant}")
            if np.max(np.abs(values.sum(axis=1) - 1.0)) > 1e-5:
                raise RuntimeError(f"PRIMARY_LAYER_NORMALIZATION_FAILURE: {record['context_id']}: {variant}")
            per_kv.append(values)
    return _normalize(np.mean(np.stack(per_kv, axis=0), axis=(0, 1)))


def semantic_metrics(selected: set[int], pages: list[dict]) -> dict:
    totals = {region: 0.0 for region in REGIONS}
    chosen = {region: 0.0 for region in REGIONS}
    for index, page in enumerate(pages):
        composition = page["page_region_composition"]
        for region in REGIONS:
            value = float(composition.get(region, 0.0))
            totals[region] += value
            if index in selected:
                chosen[region] += value
    active = [region for region, value in totals.items() if value > 0.0]
    represented = [region for region in active if chosen[region] > 0.0]
    result = {
        "semantic_region_count": len(active),
        "semantic_region_represented_count": len(represented),
        "semantic_region_coverage": len(represented) / max(1, len(active)),
    }
    for region in REGIONS:
        result[f"semantic_coverage_{region}"] = chosen[region] / max(1e-12, totals[region])
    return result


def jaccard(left: set[int], right: set[int]) -> float:
    return len(left & right) / max(1, len(left | right))


def summarize(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("status") == "SELECTED":
            groups[(row["policy"], row["task"], row["method"])].append(row)
    metrics = [
        key for key, value in rows[0].items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        and key not in {"sample_id"}
    ] if rows else []
    result = []
    for (policy, task, method), members in sorted(groups.items()):
        row = {"policy": policy, "task": task, "method": method, "context_count": len(members)}
        for metric in metrics:
            values = [float(member[metric]) for member in members if member.get(metric) is not None and math.isfinite(float(member[metric]))]
            if values:
                row[f"{metric}_mean"] = statistics.mean(values)
                row[f"{metric}_sd"] = statistics.stdev(values) if len(values) > 1 else 0.0
                row[f"{metric}_min"] = min(values)
                row[f"{metric}_max"] = max(values)
        result.append(row)
    return result


def overall_summary(rows: list[dict]) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("status") == "SELECTED":
            groups[row["policy"]].append(row)
    metrics = [
        key for key, value in rows[0].items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        and key not in {"sample_id"}
    ] if rows else []
    result = []
    for policy, members in sorted(groups.items()):
        row = {"policy": policy, "context_count": len(members)}
        for metric in metrics:
            values = [float(member[metric]) for member in members if member.get(metric) is not None and math.isfinite(float(member[metric]))]
            if values:
                row[f"{metric}_mean"] = statistics.mean(values)
                row[f"{metric}_sd"] = statistics.stdev(values) if len(values) > 1 else 0.0
        result.append(row)
    return result


def main() -> int:
    args = parse_args()
    if args.budget <= 0:
        raise RuntimeError("BUDGET_MUST_BE_POSITIVE")
    b2_root = args.b2_root.resolve()
    output = validate_output_root(args.output_root.resolve() if args.output_root else NEW_ROOT / f"outputs/stage_c1_offline_intervention_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}")
    contexts, records, integrity = validate_b2_root(b2_root)
    by_id = {row["context_id"]: row for row in contexts}
    rows: list[dict] = []
    errors: list[dict] = []
    for record in sorted(records, key=lambda row: row["context_id"]):
        context_id = record["context_id"]
        context = by_id[context_id]
        pages = record["page_metadata"][str(PAGE_SIZE)]
        if len(pages) != len({int(page["page_id"]) for page in pages}) or any(int(page["page_id"]) != i for i, page in enumerate(pages)):
            raise RuntimeError(f"PAGE_ID_CONTRACT_FAILURE: {context_id}")
        query = primary_distribution(record, "CURRENT_QUERY_ANCHOR")
        history = primary_distribution(record, "HISTORY_ANCHOR")
        profile = primary_distribution(record, "PROFILE_ANCHOR")
        if query is None or history is None:
            raise RuntimeError(f"PRIMARY_QUERY_HISTORY_MISSING: {context_id}")
        if profile is None and "PROFILE_ANCHOR" in record["anchor_token_indices"]:
            raise RuntimeError(f"PROFILE_VARIANT_MISSING_FOR_PAG: {context_id}")
        vectors = {"query": query.tolist(), "history": history.tolist()}
        if profile is not None:
            vectors["profile"] = profile.tolist()
        q_only = set()
        q_only_result = select_pages(vectors, pages, record["anchor_token_indices"]["CURRENT_QUERY_ANCHOR"], args.budget, "query_only_topk")
        q_only = set(q_only_result["selected_page_ids"])
        for policy in POLICIES:
            base = {
                "context_id": context_id, "task": record["task"], "method": record["method"],
                "sample_id": record["sample_id"], "cell_rank": context["cell_rank"], "policy": policy,
                "page_size": PAGE_SIZE, "budget_pages_requested": args.budget,
                "qk_representation_space": PRIMARY_SPACE, "anchor_aggregation": PRIMARY_AGGREGATION,
                "status": "SELECTED", "generation": False, "new_predictions": False, "gold_used": False,
            }
            if policy == "profile_only_topk" and profile is None:
                rows.append({**base, "status": "NOT_APPLICABLE", "reason": "PROFILE_ABSENT_FOR_RAG"})
                continue
            try:
                selected = select_pages(
                    vectors, pages, record["anchor_token_indices"]["CURRENT_QUERY_ANCHOR"], args.budget, policy,
                )
            except Exception as exc:
                errors.append({"context_id": context_id, "policy": policy, "error": repr(exc)})
                continue
            selected_set = set(selected["selected_page_ids"])
            if len(selected_set) != selected["selected_count"] or selected["selected_count"] != min(args.budget, len(pages)):
                errors.append({"context_id": context_id, "policy": policy, "error": "BUDGET_OR_DUPLICATE_INVARIANT"})
                continue
            rows.append({
                **base, **selected, "budget_pages_requested": args.budget,
                "overlap_with_query_only_topk": jaccard(selected_set, q_only),
                "exact_same_as_query_only_topk": selected_set == q_only,
                **semantic_metrics(selected_set, pages),
            })
    if errors:
        raise RuntimeError(f"OFFLINE_SELECTION_FAILURES: {json.dumps(errors[:5], sort_keys=True)}")
    selected_rows = [row for row in rows if row["status"] == "SELECTED"]
    expected_selected = EXPECTED_CONTEXT_COUNT * (len(POLICIES) - 1) + 100
    if len(selected_rows) != expected_selected:
        raise RuntimeError(f"SELECTION_ROW_COUNT_FAILURE: {len(selected_rows)} != {expected_selected}")
    full_rows = [row for row in selected_rows if row["policy"] == "full_shared_complement"]
    q_rows = [row for row in selected_rows if row["policy"] == "query_only_topk"]
    full_by_id, q_by_id = {row["context_id"]: row for row in full_rows}, {row["context_id"]: row for row in q_rows}
    exact_same = sum(bool(row["exact_same_as_query_only_topk"]) for row in full_rows)
    report = {
        "stage": "C1_OFFLINE_SELECTION_INTERVENTION",
        "status": "PASS",
        "b2_job_id": "5163",
        "b2_context_count": EXPECTED_CONTEXT_COUNT,
        "b2_manifest_sha256": B2_MANIFEST_SHA256,
        "protocol_sha256": PROTOCOL_SHA256,
        "page_size": PAGE_SIZE,
        "budget_pages": args.budget,
        "policy_names": list(POLICIES),
        "context_rows": len(rows),
        "selected_rows": len(selected_rows),
        "not_applicable_rows": len(rows) - len(selected_rows),
        "full_shared_complement_context_count": len(full_rows),
        "full_shared_complement_exact_query_only_count": exact_same,
        "full_shared_complement_exact_query_only_fraction": exact_same / len(full_rows),
        "full_shared_complement_mean_query_only_jaccard": statistics.mean(row["overlap_with_query_only_topk"] for row in full_rows),
        "full_shared_complement_mean_query_complement_coverage": statistics.mean(row["query_complement_coverage"] for row in full_rows),
        "full_shared_complement_mean_persona_complement_coverage": statistics.mean(row["persona_complement_coverage"] for row in full_rows),
        "full_shared_complement_mean_shared_utility_coverage": statistics.mean(row["shared_utility_coverage"] for row in full_rows),
        "full_shared_complement_mean_protected_core_coverage": statistics.mean(row["protected_core_coverage"] for row in full_rows),
        "parent_files_modified": False,
        "stage_c1_gpu_started": False,
        "generation": False,
        "new_predictions": False,
        "gold_used": False,
        "integrity": integrity,
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "selector_sha256": sha256_file(NEW_ROOT / "src/kv_innovation/shared_complement.py"),
    }
    write_jsonl(output / "tables/selection_rows.jsonl", rows)
    write_json(output / "tables/selection_summary_by_cell.json", summarize(rows))
    write_json(output / "tables/selection_summary_overall.json", overall_summary(rows))
    write_json(output / "reports/integrity.json", integrity)
    write_json(output / "reports/offline_intervention_report.json", report)
    write_json(output / "reports/query_only_comparison.json", {
        "full_shared_complement_exact_query_only_count": exact_same,
        "full_shared_complement_context_count": len(full_rows),
        "exact_equivalence_fraction": exact_same / len(full_rows),
        "mean_jaccard": statistics.mean(jaccard(set(full_by_id[c]["selected_page_ids"]), set(q_by_id[c]["selected_page_ids"])) for c in sorted(full_by_id)),
        "mean_selection_change_fraction": statistics.mean(1.0 - jaccard(set(full_by_id[c]["selected_page_ids"]), set(q_by_id[c]["selected_page_ids"])) for c in sorted(full_by_id)),
        "interpretation": "descriptive_offline_selection_only_no_generation_claim",
    })
    print(json.dumps({"status": "PASS", "output_root": str(output), **report}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

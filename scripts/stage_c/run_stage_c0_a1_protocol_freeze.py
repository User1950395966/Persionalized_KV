#!/usr/bin/env python3
"""Clarify Stage C.0-A telemetry and freeze the CPU-only Stage C.0-B protocol."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import inspect
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.kv_innovation.analysis.artifact_audit import (  # noqa: E402
    InputRegistry,
    sha256_file,
    verify_manifest_files,
    verify_primary_authorities,
)
from src.kv_innovation.analysis.outcome_association import bootstrap_mean_ci  # noqa: E402
from src.kv_innovation.analysis.semantic_regions import canonical_hash  # noqa: E402
from src.kv_innovation.analysis.stage_c0_b import (  # noqa: E402
    CANONICAL_REGIONS,
    DEFAULT_SELECTION_SEED,
    METHODS,
    PROHIBITED_SELECTION_FIELDS,
    TASKS,
    canonical_json_sha256,
    construct_pages,
    exact_anchor_schema,
    fixed_layer_blocks,
    rank_context_identities,
    validate_gqa_mapping,
)


C0A_ROOT = PROJECT_ROOT / "outputs/stage_c0_a_offline_20260811_002307"
EXPECTED_C0A_INPUT_MANIFEST_SHA256 = "ef79acf734fd589c1ef925a85dc64dae535ecfa27c7416dd84763c32d2a8ade1"
MODEL_ROOT = Path("/home/xiaopli2/models/Qwen2.5-7B-Instruct")
FULL_POLICY = "full_kv_strict_backend"
STREAMING = "streamingllm_strict_candidate"
H2O = "h2o_strict_candidate"
POLICIES = (STREAMING, H2O)
BUDGETS = (96, 192, 384)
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
    parser.add_argument("--c0a-root", type=Path, default=C0A_ROOT)
    parser.add_argument("--output-root", type=Path)
    return parser.parse_args()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def csv_bool(value: object) -> bool:
    if value in (True, "True", "true", "1", 1):
        return True
    if value in (False, "False", "false", "0", 0, ""):
        return False
    raise RuntimeError(f"INVALID_SEALED_BOOLEAN: {value!r}")


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        if not fields:
            return
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (list, dict)) else value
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
    rows = []
    for line in result.stdout.splitlines():
        path = line[3:].split(" -> ")[-1]
        if not any(path.startswith(prefix) for prefix in ADDITIVE_PREFIXES):
            rows.append(line)
    return rows


def compression_state(row: dict) -> str:
    prefill = csv_bool(row["prefill_compressed"])
    decode = csv_bool(row["decode_compressed"])
    if prefill and decode:
        return "PREFILL_AND_DECODE_COMPRESSED"
    if prefill:
        return "PREFILL_COMPRESSED_ONLY"
    if decode:
        return "DECODE_ONLY_COMPRESSED"
    return "NEVER_COMPRESSED"


def grouped_compression_rows(stage_a_rows: list[dict]) -> list[dict]:
    state_names = (
        "PREFILL_COMPRESSED_ONLY",
        "PREFILL_AND_DECODE_COMPRESSED",
        "DECODE_ONLY_COMPRESSED",
        "NEVER_COMPRESSED",
    )
    group_specs = [
        ("OVERALL", ()),
        ("TASK_METHOD_POLICY_BUDGET", ("task", "method", "policy", "budget")),
        ("TASK", ("task",)),
        ("METHOD", ("method",)),
        ("POLICY", ("policy",)),
        ("BUDGET", ("budget",)),
    ]
    output = []
    for grouping, keys in group_specs:
        groups: dict[tuple, list[dict]] = defaultdict(list)
        for row in stage_a_rows:
            groups[tuple(row[key] for key in keys)].append(row)
        for key, group in sorted(groups.items()):
            counts = Counter(compression_state(row) for row in group)
            result = {"grouping": grouping, **dict(zip(keys, key)), "record_count": len(group)}
            result.update({f"{state}_count": counts[state] for state in state_names})
            result["actually_compressed_count"] = len(group) - counts["NEVER_COMPRESSED"]
            result["decode_only_is_actually_compressed_subset"] = True
            output.append(result)
    return output


def missingness_rows(records: list[dict], stage_a_map: dict[tuple, dict]) -> tuple[list[dict], str]:
    compressed = [row for row in records if row["policy"] in POLICIES]
    enriched = []
    for row in compressed:
        stage_a = stage_a_map[(row["task"], row["prompt_method"], row["sample_key"], row["policy"], int(row["kv_budget"]))]
        enriched.append({
            "task": row["task"],
            "method": row["prompt_method"],
            "policy": row["policy"],
            "budget": int(row["kv_budget"]),
            "compression_state": compression_state(stage_a),
            "parsed_but_invalid_prediction": row["prediction_validity_status"] == "parsed_but_invalid_prediction",
            "strict_full_agreement_available": isinstance(row.get("prediction_exact_match_to_strict_full"), bool),
            "strict_full_agreement": row.get("prediction_exact_match_to_strict_full"),
            "metric_contribution_is_null": row.get("metric_contribution") is None,
        })
    group_specs = [
        ("TASK", ("task",)),
        ("METHOD", ("method",)),
        ("POLICY", ("policy",)),
        ("BUDGET", ("budget",)),
        ("COMPRESSION_STATE", ("compression_state",)),
        ("INVALID_STATUS", ("parsed_but_invalid_prediction",)),
        ("STRICT_FULL_AGREEMENT_AVAILABILITY", ("strict_full_agreement_available",)),
        ("FULL_REQUESTED_STRATUM", (
            "task", "method", "policy", "budget", "compression_state",
            "parsed_but_invalid_prediction", "strict_full_agreement_available",
        )),
    ]
    output = []
    overall_rate = sum(row["metric_contribution_is_null"] for row in enriched) / len(enriched)
    concentrated = False
    for grouping, keys in group_specs:
        groups: dict[tuple, list[dict]] = defaultdict(list)
        for row in enriched:
            groups[tuple(row[key] for key in keys)].append(row)
        for key, group in sorted(groups.items(), key=lambda item: repr(item[0])):
            missing = sum(row["metric_contribution_is_null"] for row in group)
            rate = missing / len(group)
            if missing >= 5 and rate >= 2 * overall_rate:
                concentrated = True
            output.append({
                "grouping": grouping,
                **dict(zip(keys, key)),
                "record_count": len(group),
                "null_metric_contribution_count": missing,
                "null_metric_contribution_rate": rate,
                "overall_null_rate": overall_rate,
                "concentration_rule_triggered": missing >= 5 and rate >= 2 * overall_rate,
            })
    status = "STRATUM_CONCENTRATED" if concentrated else "APPROXIMATELY_DIFFUSE"
    return output, status


def load_annotations(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def annotation_coverage_rows(annotations: list[dict]) -> tuple[list[dict], dict]:
    scopes = {
        "ALL": annotations,
        "FORMAL_PILOT": [row for row in annotations if row["evidence_source"] == "FORMAL_PILOT"],
        "STAGE_B3_SANITY": [row for row in annotations if row["evidence_source"] != "FORMAL_PILOT"],
    }
    output = []
    totals = {}
    for scope, rows in scopes.items():
        tokens = [token for row in rows for token in row["tokens"]]
        total = len(tokens)
        ambiguous = sum(bool(token["boundary_ambiguous"]) for token in tokens)
        utf8 = sum(bool(token["utf8_boundary_ambiguous"]) for token in tokens)
        cross = sum(len(token["region_overlap_fractions"]) > 1 for token in tokens)
        region_mass = Counter()
        for token in tokens:
            region_mass.update(token["region_overlap_fractions"])
        summary = {
            "row_type": "SUMMARY",
            "scope": scope,
            "total_token_count": total,
            "total_token_accounting_coverage": 1.0,
            "exact_unambiguous_token_count": total - ambiguous,
            "exact_unambiguous_region_attribution_rate": (total - ambiguous) / total,
            "boundary_ambiguous_token_count": ambiguous,
            "boundary_ambiguous_rate": ambiguous / total,
            "utf8_boundary_ambiguous_token_count": utf8,
            "semantic_cross_region_token_count": cross,
            "structural_delimiter_weighted_token_mass": region_mass["STRUCTURAL_DELIMITER"],
            "structural_delimiter_weighted_coverage": region_mass["STRUCTURAL_DELIMITER"] / total,
            "other_weighted_token_mass": region_mass["OTHER"],
            "other_weighted_coverage": region_mass["OTHER"] / total,
        }
        output.append(summary)
        totals[scope] = summary
        per_cell: dict[tuple, list[dict]] = defaultdict(list)
        for annotation in rows:
            per_cell[(annotation["task"], annotation["method"])].extend(annotation["tokens"])
        for (task, method), cell_tokens in sorted(per_cell.items()):
            cell_ambiguous = sum(bool(token["boundary_ambiguous"]) for token in cell_tokens)
            output.append({
                "row_type": "TASK_METHOD",
                "scope": scope,
                "task": task,
                "method": method,
                "total_token_count": len(cell_tokens),
                "boundary_ambiguous_token_count": cell_ambiguous,
                "boundary_ambiguous_rate": cell_ambiguous / len(cell_tokens),
            })
        pair_counter: Counter[tuple[str, str, str, str]] = Counter()
        for annotation in rows:
            for token in annotation["tokens"]:
                if not token["boundary_ambiguous"]:
                    continue
                regions = sorted(token["region_overlap_fractions"])
                pair = " <-> ".join(regions) if len(regions) > 1 else f"UTF8_ONLY_WITHIN_{regions[0]}"
                pair_counter[(annotation["task"], annotation["method"], pair, str(token["utf8_boundary_ambiguous"]))] += 1
        for (task, method, pair, utf8_flag), count in sorted(pair_counter.items()):
            output.append({
                "row_type": "REGION_PAIR",
                "scope": scope,
                "task": task,
                "method": method,
                "region_pair": pair,
                "utf8_boundary_ambiguous": utf8_flag,
                "boundary_ambiguous_token_count": count,
                "boundary_ambiguous_rate": count / totals[scope]["total_token_count"],
            })
    critical_pairs = (
        frozenset(("CURRENT_QUERY", "CANDIDATE_OR_LABEL_SPACE")),
        frozenset(("CURRENT_CONTENT", "OUTPUT_CONSTRAINT")),
        frozenset(("USER_PROFILE", "RETRIEVED_HISTORY")),
    )
    critical_counts = {" <-> ".join(sorted(pair)): 0 for pair in critical_pairs}
    for annotation in scopes["FORMAL_PILOT"]:
        for token in annotation["tokens"]:
            regions = frozenset(token["region_overlap_fractions"])
            if regions in critical_pairs:
                critical_counts[" <-> ".join(sorted(regions))] += 1
    return output, {"totals": totals, "critical_pair_counts": critical_counts}


def profile_position_rows(formal_rows: list[dict]) -> tuple[list[dict], str, dict]:
    profile_rows = [
        row for row in formal_rows
        if row["prompt_method"] == "proper_style_pag" and row["region"] == "USER_PROFILE"
    ]
    contexts = {}
    for row in profile_rows:
        key = (row["task"], row["sample_id"])
        relative = float(row["region_mean_normalized_position"])
        prompt_count = int(row["prompt_token_count"])
        profile_count = float(row["region_token_count"])
        contexts[key] = {
            "profile_relative_position": relative,
            "profile_distance_to_prompt_end": (1.0 - relative) * max(1, prompt_count - 1),
            "profile_token_count": profile_count,
            "prompt_token_count": prompt_count,
        }
    if len(contexts) != 250:
        raise RuntimeError(f"PAG_CONTEXT_COUNT_MISMATCH: {len(contexts)}")
    ordered = sorted(contexts, key=lambda key: (contexts[key]["profile_relative_position"], key[0], key[1]))
    bins = {}
    for index, key in enumerate(ordered):
        bins[key] = "early" if index * 3 < len(ordered) else "middle" if index * 3 < 2 * len(ordered) else "late"
    pairs: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for row in profile_rows:
        pairs[(row["task"], row["sample_id"], int(row["kv_budget"]))][row["policy"]] = row
    paired = []
    for (task, sample_id, budget), policies in sorted(pairs.items()):
        if set(policies) != set(POLICIES):
            raise RuntimeError("PAG_PROFILE_POLICY_PAIR_MISSING")
        h2o, streaming = policies[H2O], policies[STREAMING]
        metadata = contexts[(task, sample_id)]
        paired.append({
            "task": task,
            "sample_id": sample_id,
            "budget": budget,
            "position_bin": bins[(task, sample_id)],
            **metadata,
            "prefill_compressed": bool(h2o["prefill_compressed"]),
            "h2o_profile_layout_coverage": h2o["region_mean_layout_coverage"],
            "streaming_profile_layout_coverage": streaming["region_mean_layout_coverage"],
            "h2o_minus_streaming_profile_layout_coverage": (
                h2o["region_mean_layout_coverage"] - streaming["region_mean_layout_coverage"]
            ),
        })
    group_specs = [
        ("OVERALL", ()),
        ("POSITION_BIN", ("position_bin",)),
        ("BUDGET", ("budget",)),
        ("POSITION_BIN_BUDGET", ("position_bin", "budget")),
        ("TASK", ("task",)),
        ("TASK_POSITION_BIN", ("task", "position_bin")),
    ]
    output = []
    for population, population_rows in (
        ("ALL_PAIRED", paired),
        ("PREFILL_COMPRESSED_PRIMARY", [row for row in paired if row["prefill_compressed"]]),
    ):
        for grouping, keys in group_specs:
            groups: dict[tuple, list[dict]] = defaultdict(list)
            for row in population_rows:
                groups[tuple(row[key] for key in keys)].append(row)
            for key, group in sorted(groups.items(), key=lambda item: repr(item[0])):
                values = [row["h2o_minus_streaming_profile_layout_coverage"] for row in group]
                low, high = bootstrap_mean_ci(values, ("profile_position", population, grouping, key))
                output.append({
                    "population": population,
                    "grouping": grouping,
                    **dict(zip(keys, key)),
                    "paired_context_budget_count": len(group),
                    "power_status": "DESCRIPTIVE" if len(group) >= 20 else "UNDERPOWERED",
                    "mean_profile_relative_position": mean(row["profile_relative_position"] for row in group),
                    "mean_profile_distance_to_prompt_end": mean(row["profile_distance_to_prompt_end"] for row in group),
                    "mean_profile_token_count": mean(row["profile_token_count"] for row in group),
                    "mean_prompt_token_count": mean(row["prompt_token_count"] for row in group),
                    "mean_h2o_minus_streaming_profile_layout_coverage": mean(values),
                    "median_h2o_minus_streaming_profile_layout_coverage": median(values),
                    "bootstrap_ci_low": low,
                    "bootstrap_ci_high": high,
                    "descriptive_only": True,
                })
    primary_bins = [
        row for row in output
        if row["population"] == "PREFILL_COMPRESSED_PRIMARY" and row["grouping"] == "POSITION_BIN"
    ]
    if len(primary_bins) < 3 or any(row["paired_context_budget_count"] < 20 for row in primary_bins):
        verdict = "INCONCLUSIVE"
    elif all(row["mean_h2o_minus_streaming_profile_layout_coverage"] > 0 for row in primary_bins):
        values = [row["mean_h2o_minus_streaming_profile_layout_coverage"] for row in primary_bins]
        verdict = "POSITION_PARTIALLY_EXPLAINS" if max(values) - min(values) > 0.25 * mean(values) else "POSITION_DOES_NOT_EXPLAIN_DESCRIPTIVELY"
    else:
        verdict = "POSITION_DOMINATED"
    return output, verdict, {"context_count": len(contexts), "paired_row_count": len(paired), "bins": Counter(bins.values())}


def load_index(path: Path, identity_key: str = "logical_unit_id") -> dict[str, dict]:
    rows = read_jsonl(path)
    output = {row[identity_key]: row for row in rows}
    if len(output) != len(rows):
        raise RuntimeError(f"DUPLICATE_INDEX_IDENTITY: {path}")
    return output


def manifest_context(
    ranked: dict,
    strict: dict,
    annotation: dict,
    prompt_index: dict,
    token_index: dict,
    dependency_index: dict,
    registry: InputRegistry,
) -> dict:
    logical_unit = f"stage_b:{ranked['task']}:{ranked['method']}:{ranked['sample_id']}"
    prompt_row = prompt_index.get(logical_unit)
    token_row = token_index.get(logical_unit)
    dependency = dependency_index.get(logical_unit)
    if not prompt_row or not token_row or not dependency:
        raise RuntimeError(f"B1R_CONTEXT_JOIN_MISSING: {logical_unit}")
    formal_payload_path = Path(strict["prompt_token_ids_ref"])
    registry.register(formal_payload_path, "formal_frozen_prompt_token_payload", "FORMAL_PILOT", "PRIMARY_SEALED_EVIDENCE")
    payload = read_json(formal_payload_path)
    prompt_text_path = Path(prompt_row["prompt_text_path"])
    token_ids_path = Path(token_row["token_ids_path"])
    registry.register(
        prompt_text_path, "stage_b1r_frozen_prompt_text", "STAGE_B1R", "PRIMARY_SEALED_AUTHORITY",
        expected_sha256=prompt_row["prompt_text_sha256"],
    )
    registry.register(
        token_ids_path, "stage_b1r_frozen_token_ids", "STAGE_B1R", "PRIMARY_SEALED_AUTHORITY",
        expected_sha256=token_row["token_file_sha256"],
    )
    token_ids = read_json(token_ids_path)
    if payload["raw_prompt"] != prompt_text_path.read_text(encoding="utf-8"):
        raise RuntimeError(f"FORMAL_B1R_PROMPT_TEXT_MISMATCH: {logical_unit}")
    if payload["prompt_token_ids"] != token_ids:
        raise RuntimeError(f"FORMAL_B1R_TOKEN_IDS_MISMATCH: {logical_unit}")
    if canonical_hash(payload["raw_prompt"]) != strict["prompt_sha256"]:
        raise RuntimeError(f"FORMAL_PROMPT_HASH_MISMATCH: {logical_unit}")
    if canonical_hash(token_ids) != strict["prompt_token_sha256"] or token_row["token_ids_sha256"] != strict["prompt_token_sha256"]:
        raise RuntimeError(f"FORMAL_B1R_TOKEN_HASH_MISMATCH: {logical_unit}")
    if not dependency.get("gold_excluded") or prompt_row.get("gold_excluded_from_prompt") is not True:
        raise RuntimeError(f"GOLD_EXCLUSION_NOT_SEALED: {logical_unit}")
    if annotation["prompt_token_ids_sha256"] != strict["prompt_token_sha256"]:
        raise RuntimeError(f"ANNOTATION_TOKEN_HASH_MISMATCH: {logical_unit}")
    anchors = exact_anchor_schema(annotation)
    ambiguous_flags = [bool(row["boundary_ambiguous"]) for row in annotation["tokens"]]
    page_counts = {}
    for page_size in (16, 32, 64):
        pages = construct_pages(
            len(token_ids), annotation["region_weights"], ambiguous_flags, page_size,
            anchors["anchor_token_indices"]["CURRENT_QUERY_ANCHOR"],
        )
        page_counts[str(page_size)] = len(pages)
    profile = None
    if ranked["method"] == "proper_style_pag":
        profile_path = Path(dependency["profile_normalized_path"])
        registry.register(profile_path, "frozen_profile_registry_payload", "STAGE_B2C", "PRIMARY_SEALED_AUTHORITY")
        profile = {
            "profile_registry_entry_id": dependency["profile_registry_entry_id"],
            "profile_normalized_path": str(profile_path.resolve()),
            "profile_normalized_sha256": dependency["profile_normalized_sha256"],
            "profile_registry_manifest_sha256": dependency["profile_registry_manifest_sha256"],
        }
    result = {
        "context_id": f"stage_c0_b:{ranked['task']}:{ranked['method']}:{ranked['sample_id']}",
        "task": ranked["task"],
        "method": ranked["method"],
        "sample_id": ranked["sample_id"],
        "cell_rank": ranked["cell_rank"],
        "preregistered_split": ranked["preregistered_split"],
        "selection_seed": ranked["selection_seed"],
        "selection_sha256": ranked["selection_sha256"],
        "formal_prompt_payload_path": str(formal_payload_path.resolve()),
        "formal_prompt_payload_file_sha256": sha256_file(formal_payload_path),
        "prompt_text_path": str(prompt_text_path.resolve()),
        "prompt_sha256": strict["prompt_sha256"],
        "prompt_text_file_sha256": prompt_row["prompt_text_sha256"],
        "token_ids_path": str(token_ids_path.resolve()),
        "token_ids_sha256": strict["prompt_token_sha256"],
        "token_ids_file_sha256": token_row["token_file_sha256"],
        "prompt_token_count": len(token_ids),
        "dependency_index_path": dependency["_index_path"],
        "dependency_index_file_sha256": dependency["_index_file_sha256"],
        "dependency_artifact_id": dependency["dependency_artifact_id"],
        "dependency_sha256": dependency["dependency_sha256"],
        "profile_artifact": profile,
        "retrieval_artifact_sha256": dependency.get("selected_history_sha256") or dependency.get("top1_history_sha256"),
        "annotation_source_path": str((C0A_ROOT / "annotations/token_region_annotations.jsonl.gz").resolve()),
        "annotation_sha256": canonical_json_sha256(annotation),
        "anchor_schema": anchors,
        "page_counts": page_counts,
        "model_identifier": str(MODEL_ROOT),
        "tokenizer_identifier": token_row["tokenizer_name"],
        "tokenizer_revision": token_row["tokenizer_revision"],
        "chat_template_sha256": token_row["chat_template_sha256"],
        "technical_preflight_status": "PASS",
        "technical_exclusion_reason": None,
    }
    if PROHIBITED_SELECTION_FIELDS & set(result):
        raise RuntimeError("OUTCOME_FIELD_LEAKED_INTO_CONTEXT_MANIFEST")
    return result


def expected_output_schema() -> dict:
    return {
        "schema_version": 1,
        "format_contract": "columnar NPZ or Parquet plus JSON metadata; no prediction output",
        "context_fields": [
            "context_id", "task", "method", "sample_id", "prompt_sha256", "token_ids_sha256",
            "dependency_sha256", "annotation_sha256", "model_identifier", "tokenizer_identifier",
            "chat_template_sha256",
        ],
        "criticality_record_fields": [
            "context_id", "anchor_type", "anchor_aggregation", "qk_representation_space", "layer",
            "layer_block", "query_head_group", "kv_head", "query_heads_in_group", "page_id",
            "page_start", "page_end_exclusive", "page_region_composition", "fraction_AMBIGUOUS",
            "page_criticality_raw", "page_criticality_probability", "absolute_start_position",
            "absolute_end_position", "relative_position", "distance_to_prompt_end",
            "distance_to_current_query", "distance_to_output_boundary", "runtime_metadata_id",
        ],
        "key_bound_fields": [
            "context_id", "qk_representation_space", "layer", "kv_head", "page_id", "page_start",
            "page_end_exclusive", "key_min[128]", "key_max[128]",
        ],
        "runtime_metadata_fields": [
            "runtime_metadata_id", "transformers_version", "torch_version", "model_config_sha256",
            "attention_source_sha256", "dtype", "device_name", "gpu_memory_bytes", "elapsed_seconds",
            "peak_allocated_bytes", "ordinary_vs_hooked_equivalence_status",
        ],
        "required_precision": {
            "key_bounds": "float16 or bfloat16 with dtype recorded",
            "upper_bound_accumulation": "float32",
            "softmax_and_metrics": "float32 minimum",
        },
        "recomputability": (
            "Store size-16 pre/post-RoPE key min/max and both pre-registered MAX/MEAN derived anchor scores; "
            "size-32/64 bounds are deterministically composable from adjacent size-16 bounds."
        ),
    }


def build_protocol(architecture: dict, source_audit: dict, task_signatures: list[dict]) -> dict:
    return {
        "schema_version": 1,
        "protocol_name": "QUEST_INSPIRED_ANCHOR_CONDITIONED_PAGE_CRITICALITY",
        "project_phase": "STAGE_C_METHOD_INNOVATION",
        "stage": "STAGE_C0_B_QUERY_PERSONA_GPU_DIAGNOSTIC_PROTOCOL",
        "protocol_status": "FROZEN",
        "scientific_scope": "Q/K diagnostic only; not Quest reproduction and not a KV method",
        "b1": {
            "role": "FEASIBILITY_AND_MECHANISM_DISCOVERY_ONLY",
            "tasks": list(TASKS), "methods": list(METHODS), "contexts_per_cell": 5,
            "cell_count": 10, "context_count": 50,
            "allowed_verdicts": ["SIGNAL_PRESENT", "NO_CLEAR_SIGNAL", "TECHNICALLY_INVALID", "INCONCLUSIVE"],
            "confirmatory_claim_authorized": False,
        },
        "b2": {
            "role": "PRE_REGISTERED_CONFIRMATORY_DIAGNOSTIC",
            "contexts_per_cell": 20, "cell_count": 10, "context_count": 200,
            "selection_frozen_before_b1": True,
            "resource_adjustment_rule": (
                "Only runtime, storage, OOM, or hardware capacity observed without access to H2/H3 effect outputs may "
                "reduce every cell uniformly to the same prefix of ranks 6..25; any change requires a sealed amendment."
            ),
        },
        "sampling": {
            "seed": DEFAULT_SELECTION_SEED,
            "hash_input": "seed + U+001F + task + U+001F + method + U+001F + sample_id",
            "hash": "SHA256 lowercase hexadecimal",
            "ordering": "selection_sha256 ascending; sample_id ascending tie break",
            "b1_ranks": [1, 5], "b2_ranks": [6, 25], "technical_fallback_ranks": [26, 50],
            "technical_exclusions": [
                "missing_or_corrupt_frozen_artifact", "prompt_or_token_hash_mismatch",
                "unrecoverable_exact_annotation", "empty_required_exact_anchor",
            ],
            "fallback_rule": "first technically eligible rank >=26 in the same task-method cell",
            "selection_inputs": ["task", "method", "sample_id", "fixed_seed"],
        },
        "input_contract": {
            "prompt_source": "frozen formal-pilot/B1R-identical prompt text",
            "token_source": "frozen formal-pilot/B1R-identical token IDs",
            "prompt_rebuild": False, "retokenize": False, "retrieval_rerun": False,
            "profile_regeneration": False, "chat_template_change": False, "generation": False,
        },
        "architecture": {**architecture, **source_audit},
        "qk_extraction": {
            "forward": "one ordinary prompt-prefill forward per context; no generation",
            "implementation_location": "src/kv_innovation only",
            "baseline_attention_modification": False,
            "future_hook_contract": (
                "non-mutating Qwen2Attention forward-pre-hook with kwargs; project hidden_states through existing q_proj/k_proj, "
                "derive sealed summaries, return None, and release temporaries layerwise"
            ),
            "equivalence_acceptance": (
                "same frozen token IDs/config/cache semantics and ordinary-vs-hooked prefill final logits allclose "
                "(float32 max_abs<=1e-5, max_rel<=1e-4) on the first context of every task-method cell"
            ),
            "fail_closed_if_equivalence_fails": True,
        },
        "qk_representation_space": {
            "primary": "POST_ROPE_SHARED_GENERATION_BOUNDARY",
            "primary_definition": (
                "native post-RoPE prompt K at frozen positions; anchor Q projected from each exact anchor token hidden state "
                "and rotated at shared position prompt_token_count (the first generation position)"
            ),
            "primary_reason": (
                "matches attention/cache dot-product coordinates while placing all anchor types at one causally valid "
                "evaluation position and removing native anchor-position mismatch"
            ),
            "adaptation_warning": (
                "rebased anchor Q is a diagnostic counterfactual and is not the native attention logit emitted at that prompt token"
            ),
            "sensitivity": "PRE_ROPE_POSITION_FREE",
            "sensitivity_definition": "pre-RoPE projected anchor Q and pre-RoPE projected prompt K",
            "selection_between_spaces_after_results": False,
        },
        "anchors": {
            "token_rule": "exact unambiguous frozen annotation tokens only; boundary-ambiguous tokens excluded",
            "current_query": "CURRENT_QUERY for LaMP-1; CURRENT_CONTENT for LaMP-2/3/5/7",
            "profile": "USER_PROFILE, PAG only; absent rather than fabricated for RAG",
            "history": "RETRIEVED_HISTORY",
            "constraints_separate": [
                "SYSTEM_OR_TASK_INSTRUCTION", "CANDIDATE_OR_LABEL_SPACE when present", "OUTPUT_CONSTRAINT",
            ],
            "personalization_composite": (
                "PAG: arithmetic mean of separately normalized PROFILE and HISTORY page distributions; "
                "RAG: HISTORY distribution"
            ),
            "constraint_composite": "arithmetic mean of available separately normalized constraint distributions",
            "gold_blind": True, "prediction_blind": True, "metric_blind": True,
        },
        "pages": {
            "source": "frozen prompt token indices", "primary_size": 16, "sensitivity_sizes": [32, 64],
            "origin": 0, "last_page": "right-truncated partial page retained",
            "region_assignment": "full fractional PAGE_REGION_COMPOSITION; primary_region display-only",
        },
        "criticality": {
            "bound": "U(p,q)=sum_d max(q_d*K_min[p,d], q_d*K_max[p,d])",
            "dimensions": architecture["head_dim"],
            "gqa": "score each Q head against its floor(q_head/7) KV head before aggregation",
            "anchor_page_aggregation_primary": "MAX_OVER_ANCHOR_TOKENS",
            "anchor_page_aggregation_sensitivity": "MEAN_OVER_ANCHOR_TOKENS",
            "score_mass_normalization": "stable float32 softmax(U/sqrt(128)) over pages",
            "negative_raw_scores": "permitted; softmax is the fixed nonnegative transformation",
        },
        "layer_head_aggregation": {
            "raw_retention": "context x anchor x layer x KV-head-group x page; mapped Q-head membership recorded",
            "within_kv_group": "arithmetic mean of seven mapped Q-head page probability distributions",
            "within_layer": "arithmetic mean of four KV-head-group probability distributions",
            "global_primary": "arithmetic mean of all 28 layer probability distributions",
            "required_layer_blocks": fixed_layer_blocks(28),
            "layer_block_aggregation": "arithmetic mean within each predetermined block",
            "effect_based_aggregation_selection": False,
        },
        "h2": {
            "primary_endpoints": [
                "query-personalization-composite Top-10% page Jaccard",
                "query-personalization-composite Spearman page-rank correlation",
            ],
            "top_k_sensitivity": ["Top-5% Jaccard", "Top-20% Jaccard"],
            "other_sensitivity": ["RBO(p=0.9)", "query-profile and query-history separate PAG comparisons"],
            "primary_task_family_contrast": "distributed minus localized; lower overlap supports H2",
        },
        "h3": {
            "primary_endpoints": ["normalized entropy", "effective page fraction = exp(entropy)/page_count"],
            "primary_anchors": ["CURRENT_QUERY_ANCHOR", "PERSONALIZATION_COMPOSITE"],
            "sensitivity": ["Gini", "Top-5/10/20% cumulative mass", "effective page count"],
            "primary_task_family_contrast": "distributed minus localized; higher entropy/effective fraction supports H3",
        },
        "oracles": {
            "status": "ANALYSIS_ONLY_NO_GENERATION",
            "budgets": "matched page counts at 5%, 10%, 20% (ceil, minimum one page)",
            "QUERY_TOPK": "descending current-query criticality with page-id tie break",
            "REGION_BALANCED_TOPK": (
                "greedy equal-target fractional coverage over personalization/current-input/task-constraint/other macro regions; "
                "query score then page-id tie break"
            ),
            "QUERY_PLUS_COVERAGE": (
                "ceil(K/2) QUERY_TOPK; remaining slots greedy fractional coverage over personalization/current-input/task-constraint"
            ),
        },
        "statistics": {
            "independent_unit": "context",
            "b2_resampling": "1000-replicate percentile bootstrap within each task-method cell; equal-cell-weighted family contrast",
            "confidence_level": 0.95,
            "primary_reporting": "effect sizes, confidence intervals, task-stratified consistency",
            "formal_tests_if_reported": "two-sided permutation tests; Holm correction separately for H2 and H3 endpoint families",
            "pseudo_replication": False,
        },
        "task_semantic_signatures": task_signatures,
        "frozen_task_families": {
            "localized": ["LaMP-1", "LaMP-2"],
            "distributed": ["LaMP-3", "LaMP-5", "LaMP-7"],
        },
    }


def storage_estimate(b1_rows: list[dict]) -> dict:
    base_anchor_count = sum(len(row["anchor_schema"]["anchor_token_indices"]) for row in b1_rows)
    total_pages_16 = sum(row["page_counts"]["16"] for row in b1_rows)
    context_anchor_pages = sum(
        row["page_counts"]["16"] * len(row["anchor_schema"]["anchor_token_indices"])
        for row in b1_rows
    )
    # Two spaces, min+max, fp16, 28 layers, 4 KV heads, 128 dimensions.
    key_bound_bytes = total_pages_16 * 2 * 2 * 2 * 28 * 4 * 128
    # Two anchor aggregations, two spaces, float32 raw+probability, 28 layers, 4 KV groups.
    score_bytes = context_anchor_pages * 2 * 2 * 2 * 4 * 28 * 4
    metadata_allowance = int(0.45 * (key_bound_bytes + score_bytes))
    raw_bytes = key_bound_bytes + score_bytes + metadata_allowance
    derived_bytes = max(2_000_000, int(context_anchor_pages * 64))
    return {
        "b1_context_count": len(b1_rows),
        "base_anchor_instance_count": base_anchor_count,
        "total_primary_pages": total_pages_16,
        "context_anchor_page_count": context_anchor_pages,
        "key_bound_dense_bytes": key_bound_bytes,
        "criticality_dense_bytes": score_bytes,
        "raw_uncompressed_estimate_bytes": raw_bytes,
        "raw_uncompressed_estimate_mib": raw_bytes / 2**20,
        "expected_compressed_output_range_mib": [raw_bytes / 2**20 * 0.45, raw_bytes / 2**20 * 0.8],
        "derived_tables_estimate_bytes": derived_bytes,
        "derived_tables_estimate_mib": derived_bytes / 2**20,
        "assumptions": [
            "size-32/64 bounds composed offline from size-16 bounds",
            "no full Q/K tensors retained",
            "binary columnar storage; JSONL prohibited for dense arrays",
        ],
    }


def main() -> int:
    args = parse_args()
    project_root = args.project_root.resolve()
    c0a_root = args.c0a_root.resolve()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_root = (args.output_root or project_root / f"outputs/stage_c0_b_protocol_freeze_{timestamp}").resolve()
    output_root.mkdir(parents=True, exist_ok=False)
    before_status = git_non_stage_c_status(project_root)
    registry = InputRegistry(project_root)

    c0a_manifest = c0a_root / "input_seal/input_manifest.json"
    expected_line = (c0a_root / "input_seal/input_manifest.sha256").read_text(encoding="utf-8").split()[0]
    if expected_line != EXPECTED_C0A_INPUT_MANIFEST_SHA256 or sha256_file(c0a_manifest) != expected_line:
        raise RuntimeError("ACCEPTED_C0A_INPUT_MANIFEST_HASH_MISMATCH")
    registry.register(c0a_manifest, "accepted_stage_c0_a_input_manifest", "STAGE_C0_A", "ACCEPTED_CURRENT_AUTHORITY", expected_line)
    registry.register(c0a_root / "input_seal/input_manifest.sha256", "accepted_stage_c0_a_manifest_checksum", "STAGE_C0_A", "ACCEPTED_CURRENT_AUTHORITY")
    machine_path = c0a_root / "reports/stage_c0_a_machine_summary.json"
    registry.register(machine_path, "accepted_stage_c0_a_machine_summary", "STAGE_C0_A", "ACCEPTED_CURRENT_AUTHORITY")
    machine = read_json(machine_path)
    if machine.get("stage_c0_a_status") != "COMPLETE" or machine.get("input_seal_status") != "PASS":
        raise RuntimeError("ACCEPTED_C0A_STATUS_NOT_COMPLETE")
    authority = verify_primary_authorities(project_root, registry)

    formal_root = Path(authority["formal_root"])
    record_paths = sorted(formal_root.glob("shards/shard_*/records.jsonl"))
    records = [row for path in record_paths for row in read_jsonl(path)]
    if len(records) != 3500:
        raise RuntimeError("FORMAL_RECORD_COUNT_MISMATCH")
    stage_a_path = Path(authority["stage_a_root"]) / "compression_analysis/compression_analysis.csv"
    registry.register(stage_a_path, "stage_a_parser_v1_compression_analysis", "STAGE_A", "PRIMARY_STAGE_A_AUTHORITY")
    stage_a_rows = [row for row in read_csv(stage_a_path) if row["parser_version"] == "parser_v1"]
    if len(stage_a_rows) != 3000:
        raise RuntimeError("STAGE_A_PARSER_V1_ROW_COUNT_MISMATCH")
    stage_a_map = {
        (row["task"], row["method"], row["sample_key"], row["policy"], int(row["budget"])): row
        for row in stage_a_rows
    }
    if len(stage_a_map) != 3000:
        raise RuntimeError("STAGE_A_IDENTITY_DUPLICATE")
    taxonomy = grouped_compression_rows(stage_a_rows)
    overall_taxonomy = next(row for row in taxonomy if row["grouping"] == "OVERALL")
    if (
        overall_taxonomy["PREFILL_AND_DECODE_COMPRESSED_count"] != 2736
        or overall_taxonomy["DECODE_ONLY_COMPRESSED_count"] != 36
        or overall_taxonomy["NEVER_COMPRESSED_count"] != 228
        or overall_taxonomy["PREFILL_COMPRESSED_ONLY_count"] != 0
    ):
        raise RuntimeError("COMPRESSION_TAXONOMY_ACCEPTED_COUNT_MISMATCH")
    decode_only = [row for row in stage_a_rows if compression_state(row) == "DECODE_ONLY_COMPRESSED"]
    if any(
        csv_bool(row["prompt_over_budget"])
        or int(row["prefill_evicted_tokens"] or 0) != 0
        or int(row["decode_eviction_count"] or 0) <= 0
        or not csv_bool(row["ever_compressed"])
        for row in decode_only
    ):
        raise RuntimeError("DECODE_ONLY_TELEMETRY_DEFINITION_NOT_PROVEN")

    null_rows, null_status = missingness_rows(records, stage_a_map)
    null_count = sum(
        row.get("metric_contribution") is None for row in records if row["policy"] in POLICIES
    )
    if null_count != 21 or null_status != "STRATUM_CONCENTRATED":
        raise RuntimeError("NULL_METRIC_ACCOUNTING_MISMATCH")

    annotation_path = c0a_root / "annotations/token_region_annotations.jsonl.gz"
    registry.register(annotation_path, "accepted_stage_c0_a_token_region_annotations", "STAGE_C0_A", "ACCEPTED_CURRENT_AUTHORITY")
    annotations = load_annotations(annotation_path)
    annotation_rows, annotation_summary = annotation_coverage_rows(annotations)
    all_coverage = annotation_summary["totals"]["ALL"]
    if all_coverage["total_token_count"] != 396069 or all_coverage["boundary_ambiguous_token_count"] != 1796:
        raise RuntimeError("ANNOTATION_ACCOUNTING_ACCEPTED_COUNT_MISMATCH")

    formal_rows_path = c0a_root / "tables/formal_region_retention_context_rows.jsonl"
    registry.register(formal_rows_path, "accepted_stage_c0_a_formal_region_rows", "STAGE_C0_A", "ACCEPTED_CURRENT_AUTHORITY")
    formal_rows = read_jsonl(formal_rows_path)
    profile_rows, profile_verdict, profile_summary = profile_position_rows(formal_rows)

    formal_annotations = {
        (row["task"], row["method"], str(row["sample_id"])): row
        for row in annotations if row["evidence_source"] == "FORMAL_PILOT"
    }
    if len(formal_annotations) != 500:
        raise RuntimeError("FORMAL_ANNOTATION_IDENTITY_COUNT_MISMATCH")
    strict_records = [row for row in records if row["policy"] == FULL_POLICY]
    strict_map = {(row["task"], row["prompt_method"], str(row["sample_id"])): row for row in strict_records}
    if len(strict_map) != 500:
        raise RuntimeError("FORMAL_STRICT_CONTEXT_COUNT_MISMATCH")
    ranked = rank_context_identities(
        ({"task": key[0], "method": key[1], "sample_id": key[2]} for key in strict_map),
        DEFAULT_SELECTION_SEED,
    )

    b1r_root = Path(authority["stage_b1r_root"])
    prompt_index_path = b1r_root / "prompts/index/full_prompt_artifact_index.jsonl"
    token_index_path = b1r_root / "tokens/index/full_token_artifact_index.jsonl"
    prompt_index = load_index(prompt_index_path)
    token_index = load_index(token_index_path)
    dependency_manifest_path = b1r_root / "seal/stage_b1r_dependency_manifest.json"
    registry.register(dependency_manifest_path, "stage_b1r_dependency_manifest", "STAGE_B1R", "PRIMARY_SEALED_AUTHORITY")
    dependency_manifest = read_json(dependency_manifest_path)
    verify_manifest_files(dependency_manifest["files"], registry, "stage_b1r_dependency_index", "STAGE_B1R", "PRIMARY_SEALED_AUTHORITY")
    dependencies = {}
    for row in dependency_manifest["files"]:
        path = Path(row["path"])
        if "/rag/" not in str(path) and "/proper_style_pag/" not in str(path):
            continue
        for dependency in read_jsonl(path):
            dependency["_index_path"] = str(path.resolve())
            dependency["_index_file_sha256"] = row["sha256"]
            dependencies[dependency["logical_unit_id"]] = dependency

    model_config_path = MODEL_ROOT / "config.json"
    registry.register(model_config_path, "qwen_model_config", "MODEL_LOCAL_SNAPSHOT", "ARCHITECTURE_AUTHORITY")
    model_config = read_json(model_config_path)
    architecture = validate_gqa_mapping(
        int(model_config["num_attention_heads"]), int(model_config["num_key_value_heads"]), int(model_config["hidden_size"])
    )
    architecture["num_hidden_layers"] = int(model_config["num_hidden_layers"])
    architecture["rope_theta"] = float(model_config["rope_theta"])
    architecture["model_config_sha256"] = sha256_file(model_config_path)
    if architecture != {
        **validate_gqa_mapping(28, 4, 3584),
        "num_hidden_layers": 28,
        "rope_theta": 1_000_000.0,
        "model_config_sha256": sha256_file(model_config_path),
    }:
        raise RuntimeError("QWEN_ARCHITECTURE_CONTRACT_MISMATCH")

    import torch  # CPU-only version/provenance inspection.
    import transformers
    from transformers.models.qwen2 import modeling_qwen2

    attention_source_path = Path(inspect.getfile(modeling_qwen2)).resolve()
    registry.register(attention_source_path, "installed_qwen2_attention_source", "RUNTIME_ENVIRONMENT", "IMPLEMENTATION_AUTHORITY")
    source = attention_source_path.read_text(encoding="utf-8")
    required_source_fragments = (
        "query_states = self.q_proj(hidden_states)",
        "key_states = self.k_proj(hidden_states)",
        "query_states, key_states = apply_rotary_pos_emb",
        "key_states = repeat_kv(key, module.num_key_value_groups)",
        "repeat_interleave",
    )
    if any(fragment not in source for fragment in required_source_fragments):
        raise RuntimeError("QWEN_QK_ROPE_GQA_SOURCE_POSITION_NOT_IDENTIFIABLE")
    source_audit = {
        "runtime_transformers_version": transformers.__version__,
        "runtime_torch_version": torch.__version__,
        "attention_source_path": str(attention_source_path),
        "attention_source_sha256": sha256_file(attention_source_path),
        "q_shape": "[batch, 28, sequence, 128]",
        "k_shape": "[batch, 4, sequence, 128]",
        "dtype": "bfloat16 model; float32 bound accumulation/normalization",
        "device_layout": "future single-device sequential B1; no model loaded during freeze",
        "rope_application_location": "after q_proj/k_proj reshape and before cache update/attention dot product",
        "source_audit_status": "PASS",
    }

    manifest_rows = []
    for row in ranked:
        key = (row["task"], row["method"], row["sample_id"])
        manifest_rows.append(manifest_context(
            row, strict_map[key], formal_annotations[key], prompt_index, token_index, dependencies, registry
        ))
    if len(manifest_rows) != 500 or any(row["technical_preflight_status"] != "PASS" for row in manifest_rows):
        raise RuntimeError("C0B_FULL_ORDERED_POOL_PREFLIGHT_FAILED")
    b1_rows = [row for row in manifest_rows if row["preregistered_split"] == "B1"]
    b2_rows = [row for row in manifest_rows if row["preregistered_split"] == "B2"]
    fallback_rows = [row for row in manifest_rows if row["preregistered_split"] == "TECHNICAL_FALLBACK"]
    if len(b1_rows) != 50 or len(b2_rows) != 200 or len(fallback_rows) != 250:
        raise RuntimeError("B1_B2_PREREGISTERED_COUNT_MISMATCH")
    for rows, count in ((b1_rows, 5), (b2_rows, 20), (fallback_rows, 25)):
        counts = Counter((row["task"], row["method"]) for row in rows)
        if set(counts.values()) != {count} or len(counts) != 10:
            raise RuntimeError("B1_B2_CELL_BALANCE_MISMATCH")

    signature_csv = c0a_root / "tables/task_semantic_signatures.csv"
    registry.register(signature_csv, "accepted_stage_c0_a_task_signatures", "STAGE_C0_A", "ACCEPTED_ANALYSIS_DESCRIPTOR")
    task_signatures = read_csv(signature_csv)
    protocol = build_protocol(architecture, source_audit, task_signatures)
    storage = storage_estimate(b1_rows)
    b3_timing_path = project_root / "outputs/stage_b3_job4967_validator_correction_20260729115616/workload_calibration/job4967_timing_summary.json"
    registry.register(b3_timing_path, "accepted_stage_b3_timing_summary", "STAGE_B3", "RESOURCE_ESTIMATE_ONLY")
    b3_timing = read_json(b3_timing_path)
    gpu_estimate = {
        "stage": "STAGE_C0_B_GPU_B1",
        "exact_context_count": 50,
        "gpu_count": 1,
        "minimum_gpu_memory_gib": 24,
        "recommended_gpu_memory_gib": 40,
        "expected_peak_memory_gib_range": [18, 24],
        "oom_guarantee": False,
        "expected_runtime_minutes_range": [30, 60],
        "conservative_walltime_minutes": 90,
        "model_load_overhead_minutes_range": [2, 5],
        "stage_b3_reference": {
            "job": 4967,
            "slurm_elapsed_seconds": b3_timing["slurm_elapsed_seconds"],
            "full_kv_mean_seconds_per_record": b3_timing["by_policy"][FULL_POLICY]["mean_seconds"],
            "note": "B3 includes generation; B1 removes decode but adds per-layer Q/K summaries and two frozen spaces.",
        },
        "storage": storage,
        "expected_output_root_template": str(project_root / "outputs/stage_c0_b_gpu_b1_<timestamp>"),
    }
    leakage = {
        "status": "PASS",
        "sample_selection_uses_gold": False,
        "anchor_creation_uses_gold": False,
        "sample_selection_uses_predictions": False,
        "anchor_creation_uses_predictions": False,
        "sample_selection_uses_metrics": False,
        "anchor_creation_uses_metrics": False,
        "sample_selection_uses_invalid_status": False,
        "b2_selection_frozen_before_b1_outcome": True,
        "live_stage_b4_used": False,
        "selection_fields": ["task", "method", "sample_id", "fixed seed"],
        "prohibited_manifest_fields_absent": all(not (PROHIBITED_SELECTION_FIELDS & set(row)) for row in manifest_rows),
    }
    acceptance = {
        "C0_A1_STATUS": "COMPLETE",
        "C0_B_PROTOCOL_STATUS": "FROZEN",
        "B1_CONTEXT_COUNT": 50,
        "B1_TASK_METHOD_CELL_COUNT": 10,
        "B1_CONTEXTS_PER_CELL": 5,
        "B2_PREREGISTERED_CONTEXT_COUNT": 200,
        "B2_SELECTION_FROZEN_BEFORE_B1": True,
        "SELECTION_GOLD_BLIND": True,
        "SELECTION_PREDICTION_BLIND": True,
        "SELECTION_METRIC_BLIND": True,
        "SELECTION_INVALID_BLIND": True,
        "ANCHORS_GOLD_BLIND": True,
        "ANCHORS_PREDICTION_BLIND": True,
        "PAGE_CONSTRUCTION_FROZEN": True,
        "QK_REPRESENTATION_SPACE_FROZEN": True,
        "GQA_MAPPING_VALIDATED": True,
        "LAYER_HEAD_AGGREGATION_FROZEN": True,
        "H2_PRIMARY_ENDPOINTS_FROZEN": True,
        "H3_PRIMARY_ENDPOINTS_FROZEN": True,
        "LIVE_STAGE_B4_RESULTS_USED": False,
        "BASELINE_FILES_MODIFIED": False,
        "GPU_USED": False,
        "SLURM_SUBMITTED": False,
    }
    stop_conditions = {
        "fail_closed": True,
        "conditions": [
            "frozen prompt/token hash mismatch", "deterministic sampling construction failure",
            "sample identity mismatch across frozen sources", "selected annotation mapping failure",
            "Qwen attention/GQA ambiguity", "criticality dimensional incompatibility",
            "pre/post-RoPE position ambiguity", "outcome-dependent anchor definition",
            "insufficient B2 pool", "baseline model modification required", "live Stage B4 contamination",
            "ordinary-vs-hooked prefill equivalence failure", "nonfinite criticality score or normalization",
        ],
    }

    tables = output_root / "tables"
    write_csv(tables / "c0_a1_compression_state_taxonomy.csv", taxonomy)
    write_json(tables / "c0_a1_compression_state_taxonomy.json", taxonomy)
    write_csv(tables / "c0_a1_null_metric_distribution.csv", null_rows)
    write_json(tables / "c0_a1_null_metric_distribution.json", null_rows)
    write_csv(tables / "c0_a1_boundary_ambiguity_distribution.csv", annotation_rows)
    write_json(tables / "c0_a1_boundary_ambiguity_distribution.json", annotation_rows)
    write_csv(tables / "c0_a1_profile_position_adjusted_summary.csv", profile_rows)
    write_json(tables / "c0_a1_profile_position_adjusted_summary.json", profile_rows)
    write_jsonl(output_root / "sampling_order.jsonl", manifest_rows)
    write_jsonl(output_root / "b1_context_manifest.jsonl", b1_rows)
    write_jsonl(output_root / "b2_preregistered_context_manifest.jsonl", b2_rows)
    write_jsonl(output_root / "technical_fallback_pool.jsonl", fallback_rows)
    write_json(output_root / "protocol.json", protocol)
    write_json(output_root / "acceptance_criteria.json", acceptance)
    write_json(output_root / "stop_conditions.json", stop_conditions)
    write_json(output_root / "expected_output_schema.json", expected_output_schema())
    write_json(output_root / "gpu_resource_estimate.json", gpu_estimate)
    write_json(output_root / "leakage_audit.json", leakage)
    protocol_sha = sha256_file(output_root / "protocol.json")
    (output_root / "protocol_sha256.txt").write_text(f"{protocol_sha}  protocol.json\n", encoding="utf-8")

    registry.write(output_root / "input_seal", {
        "stage": "STAGE_C0_A1_CLARIFICATION_AND_C0_B_PROTOCOL_FREEZE",
        "live_stage_b4_results_used": False,
        "gpu_used": False,
    })
    after_status = git_non_stage_c_status(project_root)
    if after_status != before_status:
        raise RuntimeError("NON_STAGE_C_WORKTREE_CHANGED_DURING_PROTOCOL_FREEZE")
    summary = {
        "output_root": str(output_root),
        "C0_A1_STATUS": "COMPLETE",
        "COMPRESSION_TAXONOMY_STATUS": "PASS",
        "DECODE_ONLY_DEFINITION": (
            "ever_compressed=true AND prefill_compressed=false AND decode_compressed=true; sealed rows also prove "
            "prompt_over_budget=false, prefill_evicted_tokens=0, decode_eviction_count>0"
        ),
        "DECODE_ONLY_COUNT": len(decode_only),
        "compression_state_counts": {
            key.removesuffix("_count"): value for key, value in overall_taxonomy.items() if key.endswith("_count")
        },
        "NULL_METRIC_MISSINGNESS_STATUS": null_status,
        "SEALED_NULL_METRIC_CONTRIBUTION_COUNT": null_count,
        "TOTAL_TOKEN_ACCOUNTING_COVERAGE": all_coverage["total_token_accounting_coverage"],
        "EXACT_UNAMBIGUOUS_ATTRIBUTION_RATE": all_coverage["exact_unambiguous_region_attribution_rate"],
        "BOUNDARY_AMBIGUOUS_RATE": all_coverage["boundary_ambiguous_rate"],
        "BOUNDARY_AMBIGUOUS_TOKEN_COUNT": all_coverage["boundary_ambiguous_token_count"],
        "critical_boundary_pair_counts": annotation_summary["critical_pair_counts"],
        "H2O_PROFILE_POSITION_VERDICT": profile_verdict,
        "profile_position_summary": profile_summary,
        "H1_STATUS": "PARTIALLY_SUPPORTED",
        "H4_STATUS": "PARTIALLY_SUPPORTED",
        "H1_STATUS_CHANGED": False,
        "H4_STATUS_CHANGED": False,
        "C0_B_PROTOCOL_STATUS": "FROZEN",
        "B1_CONTEXT_COUNT": len(b1_rows),
        "B2_PREREGISTERED_CONTEXT_COUNT": len(b2_rows),
        "B1_B2_SELECTION_STATUS": "PASS_FROZEN_OUTCOME_BLIND",
        "QK_REPRESENTATION_SPACE": protocol["qk_representation_space"],
        "PAGE_SIZE_PRIMARY": 16,
        "PAGE_SIZE_SENSITIVITY": [32, 64],
        "ANCHOR_PAGE_AGGREGATION_PRIMARY": "MAX_OVER_ANCHOR_TOKENS",
        "LAYER_HEAD_AGGREGATION_PRIMARY": protocol["layer_head_aggregation"]["global_primary"],
        "H2_PRIMARY_ENDPOINTS": protocol["h2"]["primary_endpoints"],
        "H3_PRIMARY_ENDPOINTS": protocol["h3"]["primary_endpoints"],
        "GQA_MAPPING_STATUS": architecture["mapping_status"],
        "LEAKAGE_AUDIT_STATUS": leakage["status"],
        "GPU_RESOURCE_ESTIMATE": gpu_estimate,
        "EXPECTED_B1_OUTPUT_SIZE": storage["expected_compressed_output_range_mib"],
        "PROTOCOL_SHA256": protocol_sha,
        "BASELINE_FILES_MODIFIED": False,
        "GPU_USED": False,
        "SLURM_SUBMITTED": False,
        "STAGE_C0_B_GPU_B1_READINESS": "READY_FOR_USER_AUTHORIZATION",
        "GPU_JOB_NOT_SUBMITTED": True,
        "STAGE_C0_B_GPU_B1": "NOT_STARTED",
        "STAGE_C0_B_GPU_B2": "NOT_STARTED",
        "STAGE_C1_METHOD_DESIGN": "NOT_STARTED",
    }
    write_json(output_root / "reports/stage_c0_a1_b_protocol_freeze_summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

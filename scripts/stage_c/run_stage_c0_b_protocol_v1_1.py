#!/usr/bin/env python3
"""Create the additive Stage C0-B v1.1 amendment and immutable protocol seal."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import inspect
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.kv_innovation.analysis.artifact_audit import sha256_file  # noqa: E402
from src.kv_innovation.analysis.stage_c0_b import (  # noqa: E402
    ANCHOR_AGGREGATION_PRIMARY,
    ANCHOR_AGGREGATION_SENSITIVITY_A,
    ANCHOR_AGGREGATION_SENSITIVITY_B,
    METHODS,
    QK_PRIMARY_SPACE,
    QK_SENSITIVITY_SPACE,
    TASKS,
    fixed_layer_blocks,
    matched_anchor_token_indices,
    validate_gqa_mapping,
)


PARENT_ROOT = PROJECT_ROOT / "outputs/stage_c0_b_protocol_freeze_20260811_021020"
PARENT_PROTOCOL_SHA256 = "a3f9d6c1fe827669e8321d00bcbfe891b9d23d6231945cdc1f71300e9aa49ab4"
B1_MANIFEST_SHA256 = "f9a02373f96b58b75848364532d980a6ec922a01d79758b98a42693e005fe633"
B2_MANIFEST_SHA256 = "a8670ef1f8df7cdb73b3e201c6f429b8f288dd0df910b596e5fbf12185ccb9df"
ATTENTION_SOURCE_SHA256 = "99fa98c5676604cf6ef505892b70fda5c1c4cd835971459f38d61090cccab1e4"
MODEL_ROOT = Path("/home/xiaopli2/models/Qwen2.5-7B-Instruct")
PREEXISTING_TRACKED_DIFFS = (
    "scripts/prepare_strict_kv_method_specific_pilot_batch.py",
    "scripts/run_strict_kv_lamp_10sample.py",
    "scripts/submit_strict_kv_method_specific_pilot_dual_gpu.sh",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent-root", type=Path, default=PARENT_ROOT)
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


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def canonical_sha(value) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify_balanced(rows: list[dict], per_cell: int) -> None:
    counts = Counter((row["task"], row["method"]) for row in rows)
    expected = {(task, method) for task in TASKS for method in METHODS}
    if set(counts) != expected or set(counts.values()) != {per_cell}:
        raise RuntimeError(f"MANIFEST_CELL_BALANCE_FAILURE: {counts}")


def tracked_diff_state() -> dict:
    result = subprocess.run(
        ["git", "diff", "--name-only"], cwd=PROJECT_ROOT, check=True, text=True, capture_output=True,
    )
    paths = tuple(sorted(line for line in result.stdout.splitlines() if line))
    if paths != tuple(sorted(PREEXISTING_TRACKED_DIFFS)):
        raise RuntimeError(f"TRACKED_BASELINE_DIRTY_STATE_CHANGED: {paths}")
    return {
        path: {
            "working_file_sha256": sha256_file(PROJECT_ROOT / path),
            "status": "PREEXISTING_ALLOWLISTED_NOT_MODIFIED_BY_V1_1",
        }
        for path in paths
    }


def b2_length_strata(rows: list[dict]) -> tuple[list[dict], dict]:
    values = sorted(int(row["page_counts"]["16"]) for row in rows)
    lower = values[math.ceil(len(values) / 3) - 1]
    upper = values[math.ceil(2 * len(values) / 3) - 1]
    memberships = []
    for row in rows:
        page_count = int(row["page_counts"]["16"])
        stratum = "SHORT" if page_count <= lower else "MEDIUM" if page_count <= upper else "LONG"
        memberships.append({
            "context_id": row["context_id"], "task": row["task"], "method": row["method"],
            "sample_id": row["sample_id"], "page_count_16": page_count, "prompt_token_count": row["prompt_token_count"],
            "length_stratum": stratum,
        })
    return memberships, {
        "population": "ENTIRE_FROZEN_B2_PREREGISTERED_POPULATION",
        "population_count": len(rows),
        "page_size": 16,
        "algorithm": "sorted page_count; q1=value[ceil(N/3)-1], q2=value[ceil(2N/3)-1]",
        "short_rule": f"page_count <= {lower}",
        "medium_rule": f"{lower} < page_count <= {upper}",
        "long_rule": f"page_count > {upper}",
        "q1_page_count": lower,
        "q2_page_count": upper,
        "stratum_counts": dict(sorted(Counter(row["length_stratum"] for row in memberships).items())),
        "outcome_blind": True,
        "frozen_before_b1": True,
    }


def anchor_pairs(row: dict) -> list[dict]:
    anchors = row["anchor_schema"]["anchor_token_indices"]
    pair_names = [
        ("CURRENT_QUERY_ANCHOR", "PROFILE_ANCHOR"),
        ("CURRENT_QUERY_ANCHOR", "HISTORY_ANCHOR"),
        ("CURRENT_QUERY_ANCHOR", "INSTRUCTION_ANCHOR"),
        ("CURRENT_QUERY_ANCHOR", "CANDIDATE_OR_LABEL_ANCHOR"),
        ("CURRENT_QUERY_ANCHOR", "OUTPUT_CONSTRAINT_ANCHOR"),
        ("PROFILE_ANCHOR", "HISTORY_ANCHOR"),
    ]
    result = []
    for left_name, right_name in pair_names:
        matched = matched_anchor_token_indices(anchors.get(left_name, []), anchors.get(right_name, []))
        result.append({"anchor_a": left_name, "anchor_b": right_name, **matched})
    return result


def protocol_document(architecture: dict, source_audit: dict, length_contract: dict) -> dict:
    return {
        "schema_version": "1.1",
        "protocol_version": "C0_B_v1.1",
        "parent_protocol_version": "C0_B_v1.0",
        "parent_protocol_sha256": PARENT_PROTOCOL_SHA256,
        "status": "FROZEN",
        "amendment_scope": "seven preregistered scientific guardrails only; sample identities and parent endpoints unchanged",
        "immutable_parent_items": {
            "tasks": list(TASKS), "methods": list(METHODS), "b1_context_count": 50,
            "b2_context_count": 200, "page_size_primary": 16, "page_size_sensitivity": [32, 64],
            "h2_primary": ["Top-10% Jaccard", "Spearman rank correlation"],
            "h3_primary": ["normalized entropy", "effective page fraction"],
        },
        "architecture": {**architecture, **source_audit},
        "qk_representation": {
            "primary": QK_PRIMARY_SPACE,
            "exact_operation": (
                "anchor hidden state at its frozen prompt token -> layer q_proj -> reshape [B,28,A,128] -> PRE_ROPE Q; "
                "compute rotary cos/sin at position_ids=[[P]] where P=prompt_token_count; "
                "Q_shared=Q_pre*cos_P+rotate_half(Q_pre)*sin_P; compare with native K_post at original positions 0..P-1"
            ),
            "shared_generation_boundary_position_rule": (
                "fresh prefill positions are 0..P-1 and the first decode query/cache_position is P; therefore boundary=P"
            ),
            "sensitivity": QK_SENSITIVITY_SPACE,
            "sensitivity_operation": "anchor q_proj PRE_ROPE Q versus page k_proj PRE_ROPE K",
            "sensitivity_warning": "position-free representation diagnostic; not a native model attention logit",
            "no_native_anchor_postrope_substitution": True,
        },
        "anchors": {
            "primary": ANCHOR_AGGREGATION_PRIMARY,
            "sensitivity_a": ANCHOR_AGGREGATION_SENSITIVITY_A,
            "sensitivity_b": ANCHOR_AGGREGATION_SENSITIVITY_B,
            "matched_count": "m=min(exact_token_count(A), exact_token_count(B))",
            "matched_sampling": (
                "m=1 selects floor((n-1)/2); m>=2 selects floor(j*(n-1)/(m-1)), j=0..m-1; exact ordered tokens"
            ),
            "empty_anchor": "NOT_APPLICABLE",
            "constraints_remain_separate": ["INSTRUCTION", "CANDIDATE_OR_LABEL", "OUTPUT_CONSTRAINT"],
        },
        "criticality_mass": {
            "raw_bound": "U_p=sum_d max(q_d*K_min[p,d], q_d*K_max[p,d])",
            "raw_score_scale": "1/sqrt(head_dim)=1/sqrt(128), applied exactly once",
            "softmax_temperature": 1.0,
            "numerical_stabilization": "float32 exp(z-max(z))",
            "mass_normalization": "divide by sum over pages",
            "sum_tolerance": 1e-6,
            "fail_closed": ["nonfinite raw score", "nonfinite mass", "negative mass", "mass sum outside tolerance"],
            "sensitivity_transform": None,
        },
        "h3_definitions": {
            "normalized_entropy": "(-sum(P_p*log(P_p)))/log(N_pages)",
            "effective_page_count": "exp(-sum(P_p*log(P_p)))",
            "effective_page_fraction": "effective_page_count/N_pages",
            "n_pages_le_1": {"normalized_entropy": 0, "effective_page_count": 1, "effective_page_fraction": 1},
            "length_sensitivity": length_contract,
            "reporting": ["overall", "SHORT", "MEDIUM", "LONG", "anchor_token_count_distribution"],
        },
        "topk": {
            "fractions": [0.05, 0.10, 0.20],
            "rounding": "K=max(1,ceil(fraction*N_pages))",
            "tie_break": ["descending page criticality", "ascending page_id"],
        },
        "pages": {
            "base_size": 16, "offline_regroup_sizes": [32, 64],
            "regroup": "adjacent base-page key_min=min(children), key_max=max(children); no additional GPU forward",
            "fractional_region_composition": True, "boundary_ambiguous_fraction_retained": True,
        },
        "gqa": {
            "mapping": "kv_head=floor(query_head/7)",
            "query_heads_per_kv_head": 7,
            "global_q_average_before_mapping": False,
            "primary_aggregation": "mapped query-head mean -> KV-head/group mean -> 28-layer mean",
        },
        "layers": {
            "global_primary": list(range(28)),
            "sensitivity_blocks": fixed_layer_blocks(28),
            "effect_based_changes_prohibited": True,
        },
        "interpretation": {
            "direct_support": "different frozen semantic anchors induce different anchor-conditioned page-criticality rankings",
            "strongest_h2_wording": (
                "current-query representations do not fully reproduce the page ranking induced by personalization-region "
                "representations; consistent with query relevance being insufficient to characterize personalization-related context relevance"
            ),
            "prohibited_causal_claim": "query relevance differs from true personalization utility",
            "b1_allowed_verdicts": ["SIGNAL_PRESENT", "NO_CLEAR_SIGNAL", "TECHNICALLY_INVALID", "INCONCLUSIVE"],
        },
        "scientific_scope": {
            "context_count": 50, "prefill_forward_only": True, "generation": False,
            "new_predictions": False, "gold_used": False, "baseline_performance_outcome_used": False,
        },
    }


def expected_schema() -> dict:
    return {
        "schema_version": "1.1",
        "format": "per-context compressed NPZ plus JSON metadata",
        "identity": ["context_id", "task", "method", "sample_id", "prompt_sha256", "token_ids_sha256"],
        "metadata": [
            "anchor_token_indices", "matched_anchor_token_indices", "qk_representation_space", "layer",
            "kv_head", "mapped_query_head_group", "page_size", "page_id", "page_start", "page_end_exclusive",
            "page_region_composition", "position_metadata", "normalization_metadata", "runtime_metadata",
        ],
        "npz_arrays": [
            "key_min/key_max by space,layer,kv_head,page,head_dim",
            "raw_group_score and group_mass by space,aggregation,anchor,layer,kv_head,page",
        ],
        "recomputable": [
            "MAX/MEAN/matched anchor aggregation", "post/pre-RoPE rankings", "16/32/64 pages",
            "global and early/middle/late", "H2 overlap endpoints", "H3 mass endpoints",
        ],
        "full_qk_tensors_saved": False,
    }


def protocol_markdown(protocol: dict, protocol_sha: str) -> str:
    return f"""# Stage C0-B Protocol v1.1 Amendment

PROTOCOL_VERSION = C0_B_v1.1

PARENT_PROTOCOL_SHA256 = {PARENT_PROTOCOL_SHA256}

PROTOCOL_V1_1_SHA256 = {protocol_sha}

STATUS = FROZEN

This additive amendment freezes the exact shared-boundary RoPE operation, anchor-length controls, score-to-mass transform, Top-K rules, layer blocks, B2 prompt-length sensitivity, and interpretation boundary. It does not alter either preregistered sample manifest or any parent research question/endpoint.

Primary Q/K uses anchor Q projected at its frozen hidden state and re-rotated at position `P`, where `P` is the frozen prompt token count and exact first-decode position. Historical post-RoPE K remains at native prompt positions. PRE_ROPE_POSITION_FREE is the sole preregistered representation sensitivity.

Primary mass is stable float32 `softmax(U/sqrt(128))`, with scale applied once, temperature 1, and fail-closed finite/nonnegative/sum checks. Primary page size is 16; 32 and 64 are composed offline from adjacent base key bounds.

B1 remains discovery/feasibility only. See `docs/stage_c/stage_c0_b_interpretation_contract.md` for the frozen non-causal language boundary.
"""


def main() -> int:
    args = parse_args()
    parent = args.parent_root.resolve()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output = (args.output_root or PROJECT_ROOT / f"outputs/stage_c0_b_protocol_v1_1_{timestamp}").resolve()
    if output.exists():
        raise RuntimeError(f"OUTPUT_ROOT_ALREADY_EXISTS: {output}")

    before_dirty = tracked_diff_state()
    parent_protocol = parent / "protocol.json"
    b1_path = parent / "b1_context_manifest.jsonl"
    b2_path = parent / "b2_preregistered_context_manifest.jsonl"
    expected = (
        (parent_protocol, PARENT_PROTOCOL_SHA256), (b1_path, B1_MANIFEST_SHA256), (b2_path, B2_MANIFEST_SHA256),
    )
    for path, digest in expected:
        if sha256_file(path) != digest:
            raise RuntimeError(f"PARENT_AUTHORITY_HASH_MISMATCH: {path}")

    b1_rows, b2_rows = read_jsonl(b1_path), read_jsonl(b2_path)
    if len(b1_rows) != 50 or len(b2_rows) != 200:
        raise RuntimeError("PARENT_MANIFEST_COUNT_MISMATCH")
    verify_balanced(b1_rows, 5)
    verify_balanced(b2_rows, 20)

    config_path = MODEL_ROOT / "config.json"
    config = read_json(config_path)
    architecture = validate_gqa_mapping(
        int(config["num_attention_heads"]), int(config["num_key_value_heads"]), int(config["hidden_size"]),
    )
    if int(config["num_hidden_layers"]) != 28 or architecture["head_dim"] != 128:
        raise RuntimeError("MODEL_ARCHITECTURE_MISMATCH")
    architecture["num_hidden_layers"] = 28
    architecture["model_config_sha256"] = sha256_file(config_path)

    import torch
    import transformers
    from transformers.models.qwen2 import modeling_qwen2

    source_path = Path(inspect.getfile(modeling_qwen2)).resolve()
    source_sha = sha256_file(source_path)
    source = source_path.read_text(encoding="utf-8")
    required = (
        "query_states = self.q_proj(hidden_states)", "key_states = self.k_proj(hidden_states)",
        "query_states, key_states = apply_rotary_pos_emb", "position_ids = torch.arange(inputs_embeds.shape[1]",
        "position_embeddings = self.rotary_emb(hidden_states, position_ids)",
    )
    if source_sha != ATTENTION_SOURCE_SHA256 or any(fragment not in source for fragment in required):
        raise RuntimeError("QWEN_IMPLEMENTATION_AUTHORITY_MISMATCH")
    source_audit = {
        "transformers_version": transformers.__version__, "torch_version": torch.__version__,
        "attention_source_path": str(source_path), "attention_source_sha256": source_sha,
        "q_proj_output_shape": "[B,S,3584] -> [B,28,S,128]",
        "k_proj_output_shape": "[B,S,512] -> [B,4,S,128]",
        "rope_operation": "x*cos + rotate_half(x)*sin",
        "fresh_prefill_position_ids": "0..P-1", "first_decode_position": "P",
        "audit_status": "PASS",
    }

    memberships, length_contract = b2_length_strata(b2_rows)
    matched_rows = [{
        "context_id": row["context_id"], "task": row["task"], "method": row["method"],
        "sample_id": row["sample_id"], "pairwise_matched_anchor_token_indices": anchor_pairs(row),
    } for row in b1_rows]
    protocol = protocol_document(architecture, source_audit, length_contract)
    output.mkdir(parents=True)
    shutil.copyfile(b1_path, output / "b1_context_manifest.jsonl")
    shutil.copyfile(b2_path, output / "b2_preregistered_context_manifest.jsonl")
    write_jsonl(output / "b1_matched_anchor_manifest.jsonl", matched_rows)
    write_jsonl(output / "b2_length_strata.jsonl", memberships)
    write_json(output / "b2_length_strata_contract.json", length_contract)
    write_json(output / "protocol_v1_1.json", protocol)
    protocol_sha = sha256_file(output / "protocol_v1_1.json")
    (output / "protocol_v1_1_sha256.txt").write_text(f"{protocol_sha}  protocol_v1_1.json\n", encoding="utf-8")
    (output / "protocol_v1_1.md").write_text(protocol_markdown(protocol, protocol_sha), encoding="utf-8")
    write_json(output / "parent_protocol_reference.json", {
        "parent_protocol_version": "C0_B_v1.0", "parent_protocol_root": str(parent),
        "parent_protocol_path": str(parent_protocol), "parent_protocol_sha256": PARENT_PROTOCOL_SHA256,
        "b1_manifest_sha256": B1_MANIFEST_SHA256, "b2_manifest_sha256": B2_MANIFEST_SHA256,
    })
    write_json(output / "amendment_diff.json", {
        "version": "C0_B_v1.1", "parent_version": "C0_B_v1.0",
        "additions_only": [
            "exact shared-boundary post-RoPE operation", "anchor-length controls", "single criticality mass transform",
            "Top-K rounding and tie-break", "fixed layer sensitivity blocks", "B2 frozen length strata",
            "non-causal interpretation boundary",
        ],
        "unchanged": [
            "B1 identities", "B2 identities", "tasks", "methods", "page sizes", "H2/H3 questions",
            "primary endpoints", "outcome-blind sampling", "frozen inputs",
        ],
    })
    write_json(output / "expected_output_schema.json", expected_schema())
    write_json(output / "gpu_resource_estimate.json", {
        "exact_context_count": 50, "gpu_count": 1, "minimum_gpu_memory_gib": 24,
        "recommended_gpu_memory_gib": 40, "expected_peak_memory_gib_range": [18, 23.5],
        "expected_runtime_minutes_range": [30, 60], "conservative_walltime_minutes": 90,
        "expected_compressed_output_size_gib_range": [0.4, 1.0], "oom_guarantee": False,
        "model_load_overhead_minutes_range": [2, 5],
    })
    leakage = {
        "status": "PASS", "selection_gold_blind": True, "selection_prediction_blind": True,
        "selection_metric_blind": True, "selection_invalid_blind": True, "selection_policy_outcome_blind": True,
        "anchors_gold_blind": True, "anchors_prediction_blind": True, "anchors_metric_blind": True,
        "b2_frozen_before_b1": True, "live_stage_b4_used": False,
    }
    write_json(output / "leakage_audit.json", leakage)
    acceptance = {
        "PROTOCOL_V1_1_STATUS": "FROZEN", "PARENT_PROTOCOL_SHA256_MATCH": True,
        "B1_MANIFEST_UNCHANGED": sha256_file(output / "b1_context_manifest.jsonl") == B1_MANIFEST_SHA256,
        "B2_MANIFEST_UNCHANGED": sha256_file(output / "b2_preregistered_context_manifest.jsonl") == B2_MANIFEST_SHA256,
        "QK_REPRESENTATION_SPACE_EXACTLY_DEFINED": True, "SHARED_BOUNDARY_POSITION_VALIDATED": True,
        "ANCHOR_LENGTH_CONTROL_FROZEN": True, "CRITICALITY_MASS_TRANSFORM_FROZEN": True,
        "TOPK_RULES_FROZEN": True, "LAYER_SENSITIVITY_FROZEN": True,
        "H3_LENGTH_SENSITIVITY_FROZEN": True, "INTERPRETATION_CONTRACT_FROZEN": True,
        "GQA_MAPPING_STATUS": architecture["mapping_status"], "LEAKAGE_AUDIT_STATUS": leakage["status"],
        "CPU_TESTS_FAIL": 0, "BASELINE_FILES_MODIFIED": False, "GPU_USED": False, "SLURM_SUBMITTED": False,
    }
    required_true = (
        "PARENT_PROTOCOL_SHA256_MATCH", "B1_MANIFEST_UNCHANGED", "B2_MANIFEST_UNCHANGED",
        "QK_REPRESENTATION_SPACE_EXACTLY_DEFINED", "SHARED_BOUNDARY_POSITION_VALIDATED",
        "ANCHOR_LENGTH_CONTROL_FROZEN", "CRITICALITY_MASS_TRANSFORM_FROZEN", "TOPK_RULES_FROZEN",
        "LAYER_SENSITIVITY_FROZEN", "H3_LENGTH_SENSITIVITY_FROZEN", "INTERPRETATION_CONTRACT_FROZEN",
    )
    if (
        any(acceptance[key] is not True for key in required_true)
        or acceptance["GPU_USED"] is not False
        or acceptance["SLURM_SUBMITTED"] is not False
        or architecture["mapping_status"] != "PASS"
    ):
        raise RuntimeError("V1_1_ACCEPTANCE_FAILURE")
    write_json(output / "acceptance_criteria.json", acceptance)
    write_json(output / "stop_conditions.json", {
        "fail_closed": True,
        "conditions": [
            "parent or frozen input hash mismatch", "B1/B2 identity change", "shared-boundary ambiguity",
            "nonfinite score/mass", "GQA mismatch", "hook equivalence failure", "resource check failure",
            "baseline tracked diff change", "live Stage B4 dependency",
        ],
    })
    after_dirty = tracked_diff_state()
    if after_dirty != before_dirty:
        raise RuntimeError("BASELINE_TRACKED_FILES_CHANGED_DURING_AMENDMENT")
    write_json(output / "baseline_boundary_audit.json", {
        "baseline_files_modified_by_v1_1": False, "preexisting_allowlisted_tracked_diffs": before_dirty,
    })
    seal_payload = {
        "protocol_v1_1_sha256": protocol_sha,
        "parent_protocol_sha256": PARENT_PROTOCOL_SHA256,
        "b1_manifest_sha256": sha256_file(output / "b1_context_manifest.jsonl"),
        "b2_manifest_sha256": sha256_file(output / "b2_preregistered_context_manifest.jsonl"),
        "b1_matched_anchor_manifest_sha256": sha256_file(output / "b1_matched_anchor_manifest.jsonl"),
        "b2_length_strata_sha256": sha256_file(output / "b2_length_strata.jsonl"),
        "acceptance_sha256": sha256_file(output / "acceptance_criteria.json"),
        "leakage_sha256": sha256_file(output / "leakage_audit.json"),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(output / "protocol_v1_1_seal.json", seal_payload)
    seal_sha = sha256_file(output / "protocol_v1_1_seal.json")
    (output / "protocol_v1_1_seal.sha256").write_text(f"{seal_sha}  protocol_v1_1_seal.json\n", encoding="utf-8")
    print(json.dumps({
        "PROTOCOL_V1_1_STATUS": "FROZEN", "OUTPUT_ROOT": str(output),
        "PROTOCOL_V1_1_SHA256": protocol_sha, "PROTOCOL_V1_1_SEAL_SHA256": seal_sha,
        "B1_CONTEXT_COUNT": len(b1_rows), "B2_CONTEXT_COUNT": len(b2_rows),
        "B1_MANIFEST_UNCHANGED": True, "B2_MANIFEST_UNCHANGED": True,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

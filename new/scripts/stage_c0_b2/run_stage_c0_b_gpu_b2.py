#!/usr/bin/env python3
"""Run the sealed 200-context Stage C0-B v1.1 B2 prefill-only Q/K diagnostic.

This runner is intentionally isolated under ``model_lamp/new``.  Frozen
protocol inputs and baseline implementation modules are read from the parent
tree; all records, arrays, logs, and progress state are written to the new
output root.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time


NEW_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = NEW_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.kv_innovation.analysis.artifact_audit import sha256_file  # noqa: E402
from src.kv_innovation.analysis.semantic_regions import canonical_hash  # noqa: E402
from src.kv_innovation.analysis.stage_c0_b import (  # noqa: E402
    CANONICAL_REGIONS,
    canonical_json_sha256,
    construct_pages,
    matched_anchor_token_indices,
)
from src.kv_innovation.diagnostics.qk_observer_v1_1 import Qwen2QKObserverV11  # noqa: E402


PROTOCOL_ROOT = PROJECT_ROOT / "outputs/stage_c0_b_protocol_v1_1_20260811_043104"
PROTOCOL_SHA256 = "bd6286ab38de29a6dc7bed7591eccd6c295502f3d8c2c72b2f14b277602f02bc"
PROTOCOL_SEAL_SHA256 = "f48f30308adbdb26e9fa6c7147b81df65becc89eb2c7659b0b9221b59a1f4624"
PARENT_PROTOCOL_SHA256 = "a3f9d6c1fe827669e8321d00bcbfe891b9d23d6231945cdc1f71300e9aa49ab4"
B1_MANIFEST_SHA256 = "f9a02373f96b58b75848364532d980a6ec922a01d79758b98a42693e005fe633"
B2_MANIFEST_SHA256 = "a8670ef1f8df7cdb73b3e201c6f429b8f288dd0df910b596e5fbf12185ccb9df"
EXPECTED_CONTEXT_COUNT = 200
EXPECTED_GATE_COUNT = 10
MODEL_ROOT = Path("/home/xiaopli2/models/Qwen2.5-7B-Instruct")
MINIMUM_GPU_MEMORY_BYTES = 24 * 2**30


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--protocol-root", type=Path, default=PROTOCOL_ROOT)
    parser.add_argument("--model-root", type=Path, default=MODEL_ROOT)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_npz(path: Path, arrays: dict) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def safe_name(context_id: str) -> str:
    return context_id.replace(":", "__")


def load_annotations(
    path: Path,
    selected: set[tuple[str, str, str]],
    expected_hashes: dict[tuple[str, str, str], str],
) -> dict[tuple[str, str, str], dict]:
    """Resolve duplicate source keys exclusively through manifest-pinned hashes."""
    result: dict[tuple[str, str, str], dict] = {}
    match_counts: Counter = Counter()
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            key = (row["task"], row["method"], str(row["sample_id"]))
            if key in selected and canonical_json_sha256(row) == expected_hashes[key]:
                match_counts[key] += 1
                if match_counts[key] != 1:
                    raise RuntimeError(f"AMBIGUOUS_MANIFEST_PINNED_ANNOTATION: {key}")
                result[key] = row
    if set(result) != selected or set(match_counts.values()) != {1}:
        raise RuntimeError("SELECTED_ANNOTATION_IDENTITY_MISMATCH")
    return result


def load_dependency_indexes(contexts: list[dict]) -> dict[str, dict]:
    result = {}
    for path_string in sorted({row["dependency_index_path"] for row in contexts}):
        for row in read_jsonl(Path(path_string)):
            result[row["dependency_artifact_id"]] = row
    return result


def verify_context(context: dict, annotation: dict, dependencies: dict[str, dict]) -> list[int]:
    prompt_path = Path(context["prompt_text_path"])
    token_path = Path(context["token_ids_path"])
    payload_path = Path(context["formal_prompt_payload_path"])
    dependency_path = Path(context["dependency_index_path"])
    checks = (
        (prompt_path, context["prompt_text_file_sha256"]),
        (token_path, context["token_ids_file_sha256"]),
        (payload_path, context["formal_prompt_payload_file_sha256"]),
        (dependency_path, context["dependency_index_file_sha256"]),
    )
    for path, expected in checks:
        if not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError(f"FROZEN_INPUT_FILE_HASH_MISMATCH: {context['context_id']}: {path}")
    prompt_text = prompt_path.read_text(encoding="utf-8")
    token_ids = read_json(token_path)
    payload = read_json(payload_path)
    if (
        canonical_hash(prompt_text) != context["prompt_sha256"]
        or canonical_hash(token_ids) != context["token_ids_sha256"]
        or payload.get("raw_prompt") != prompt_text
        or payload.get("prompt_token_ids") != token_ids
        or len(token_ids) != int(context["prompt_token_count"])
    ):
        raise RuntimeError(f"FROZEN_PROMPT_TOKEN_CONTRACT_MISMATCH: {context['context_id']}")
    dependency = dependencies.get(context["dependency_artifact_id"])
    if dependency is None or dependency.get("dependency_sha256") != context["dependency_sha256"]:
        raise RuntimeError(f"DEPENDENCY_ARTIFACT_MISMATCH: {context['context_id']}")
    if canonical_json_sha256(annotation) != context["annotation_sha256"]:
        raise RuntimeError(f"ANNOTATION_HASH_MISMATCH: {context['context_id']}")
    if annotation.get("prompt_token_ids_sha256") != context["token_ids_sha256"]:
        raise RuntimeError(f"ANNOTATION_TOKEN_REFERENCE_MISMATCH: {context['context_id']}")
    if [int(token["token_id"]) for token in annotation["tokens"]] != token_ids:
        raise RuntimeError(f"ANNOTATION_TOKEN_SEQUENCE_MISMATCH: {context['context_id']}")
    return [int(value) for value in token_ids]


def pages_for_annotation(context: dict, annotation: dict) -> dict[int, list[dict]]:
    ambiguous = [bool(token["boundary_ambiguous"]) for token in annotation["tokens"]]
    pages = {}
    for page_size in (16, 32, 64):
        rows = construct_pages(
            int(context["prompt_token_count"]), annotation["region_weights"], ambiguous, page_size,
            context["anchor_schema"]["anchor_token_indices"]["CURRENT_QUERY_ANCHOR"],
        )
        if len(rows) != int(context["page_counts"][str(page_size)]):
            raise RuntimeError(f"PAGE_COUNT_MISMATCH: {context['context_id']}: {page_size}")
        pages[page_size] = rows
    return pages


def cache_shapes(cache) -> list[dict]:
    rows = []
    layers = getattr(cache, "layers", None)
    if layers is None or len(layers) != 28:
        raise RuntimeError("CACHE_LAYER_CONTRACT_MISMATCH")
    for index, layer in enumerate(layers):
        keys = getattr(layer, "keys", None)
        values = getattr(layer, "values", None)
        if keys is None or values is None:
            raise RuntimeError("CACHE_TENSOR_UNAVAILABLE")
        rows.append({"layer": index, "key_shape": list(keys.shape), "value_shape": list(values.shape)})
    return rows


def run_context(*, model, context: dict, annotation: dict, matched: dict, token_ids: list[int], gate: bool):
    import torch

    pages = pages_for_annotation(context, annotation)
    device = next(model.parameters()).device
    inputs = torch.tensor([token_ids], dtype=torch.long, device=device)
    position_ids = torch.arange(len(token_ids), dtype=torch.long, device=device).unsqueeze(0)
    reference = None
    reference_cache_shapes = None
    if gate:
        with torch.inference_mode():
            reference = model.model(
                input_ids=inputs, position_ids=position_ids, use_cache=True, return_dict=True,
            )
        reference_cache_shapes = cache_shapes(reference.past_key_values)

    observer = Qwen2QKObserverV11(model=model, context=context, matched_contract=matched, pages_by_size=pages)
    observer.install()
    try:
        with torch.inference_mode():
            observed = model.model(
                input_ids=inputs, position_ids=position_ids, use_cache=True, return_dict=True,
            )
    finally:
        observer.remove()
    observed_cache_shapes = cache_shapes(observed.past_key_values)
    equivalence = {"required": gate, "status": "NOT_REQUIRED_AFTER_GATE"}
    if gate:
        difference = (reference.last_hidden_state.float() - observed.last_hidden_state.float()).abs()
        denominator = reference.last_hidden_state.float().abs().clamp_min(1e-8)
        max_abs = float(difference.max().item())
        max_rel = float((difference / denominator).max().item())
        equivalence = {
            "required": True,
            "input_ids_equal": True,
            "final_hidden_state_max_abs": max_abs,
            "final_hidden_state_max_rel": max_rel,
            "final_hidden_state_within_tolerance": max_abs <= 1e-5 and max_rel <= 1e-4,
            "cache_shapes_equal": reference_cache_shapes == observed_cache_shapes,
            "layer_count_equal_28": len(observed_cache_shapes) == 28,
            "gqa_mapping_equal_28_to_4": True,
            "position_semantics": observer.position_semantics_status,
        }
        equivalence["status"] = "PASS" if all((
            equivalence["final_hidden_state_within_tolerance"], equivalence["cache_shapes_equal"],
            equivalence["layer_count_equal_28"], equivalence["gqa_mapping_equal_28_to_4"],
            equivalence["position_semantics"] == "PASS",
        )) else "FAIL"
        if equivalence["status"] != "PASS":
            raise RuntimeError(f"HOOK_EQUIVALENCE_FAILURE: {context['context_id']}: {equivalence}")
    arrays, diagnostic = observer.finalize()
    del observed
    if reference is not None:
        del reference
    return arrays, diagnostic, pages, equivalence, observed_cache_shapes


def matched_contract_for_context(context: dict) -> dict:
    anchors = context["anchor_schema"]["anchor_token_indices"]
    pair_names = (
        ("CURRENT_QUERY_ANCHOR", "PROFILE_ANCHOR"),
        ("CURRENT_QUERY_ANCHOR", "HISTORY_ANCHOR"),
        ("CURRENT_QUERY_ANCHOR", "INSTRUCTION_ANCHOR"),
        ("CURRENT_QUERY_ANCHOR", "CANDIDATE_OR_LABEL_ANCHOR"),
        ("CURRENT_QUERY_ANCHOR", "OUTPUT_CONSTRAINT_ANCHOR"),
        ("PROFILE_ANCHOR", "HISTORY_ANCHOR"),
    )
    pairs = []
    for left, right in pair_names:
        pairs.append({"anchor_a": left, "anchor_b": right,
                      **matched_anchor_token_indices(anchors.get(left, []), anchors.get(right, []))})
    return {"context_id": context["context_id"],
            "pairwise_matched_anchor_token_indices": pairs}


def verify_protocol(protocol_root: Path) -> tuple[list[dict], dict[str, dict]]:
    if (
        sha256_file(protocol_root / "protocol_v1_1.json") != PROTOCOL_SHA256
        or sha256_file(protocol_root / "protocol_v1_1_seal.json") != PROTOCOL_SEAL_SHA256
        or sha256_file(protocol_root / "b1_context_manifest.jsonl") != B1_MANIFEST_SHA256
    ):
        raise RuntimeError("PROTOCOL_V1_1_SEAL_MISMATCH")
    parent = read_json(protocol_root / "parent_protocol_reference.json")
    if parent["parent_protocol_sha256"] != PARENT_PROTOCOL_SHA256:
        raise RuntimeError("PARENT_PROTOCOL_REFERENCE_MISMATCH")
    b2_path = protocol_root / "b2_preregistered_context_manifest.jsonl"
    if sha256_file(b2_path) != B2_MANIFEST_SHA256:
        raise RuntimeError("B2_MANIFEST_SHA256_MISMATCH")
    contexts = read_jsonl(b2_path)
    matched = {row["context_id"]: matched_contract_for_context(row) for row in contexts}
    counts = Counter((row["task"], row["method"]) for row in contexts)
    if (len(contexts) != EXPECTED_CONTEXT_COUNT or len(counts) != 10
            or set(counts.values()) != {20} or set(matched) != {row["context_id"] for row in contexts}):
        raise RuntimeError("B2_MANIFEST_RUNTIME_CONTRACT_MISMATCH")
    return contexts, matched


def main() -> int:
    args = parse_args()
    output = args.output_root.resolve()
    protocol_root = args.protocol_root.resolve()
    model_root = args.model_root.resolve()
    if not output.is_dir() or not model_root.is_dir():
        raise RuntimeError("RUNTIME_ROOT_MISSING")
    contexts, matched_map = verify_protocol(protocol_root)
    if not args.resume and any((output / "records").glob("*.json")):
        raise RuntimeError("NONEMPTY_RECORD_ROOT_REQUIRES_RESUME")

    selected = {(row["task"], row["method"], str(row["sample_id"])) for row in contexts}
    annotation_path = Path(contexts[0]["annotation_source_path"])
    if any(Path(row["annotation_source_path"]) != annotation_path for row in contexts):
        raise RuntimeError("MULTIPLE_ANNOTATION_AUTHORITIES")
    expected_annotation_hashes = {
        (row["task"], row["method"], str(row["sample_id"])): row["annotation_sha256"]
        for row in contexts
    }
    annotations = load_annotations(annotation_path, selected, expected_annotation_hashes)
    dependencies = load_dependency_indexes(contexts)
    verified_tokens = {}
    for context in contexts:
        key = (context["task"], context["method"], str(context["sample_id"]))
        verified_tokens[context["context_id"]] = verify_context(context, annotations[key], dependencies)

    import torch
    import transformers
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(f"B2_REQUIRES_EXACTLY_ONE_VISIBLE_GPU: {torch.cuda.device_count()}")
    properties = torch.cuda.get_device_properties(0)
    if properties.total_memory < MINIMUM_GPU_MEMORY_BYTES:
        raise RuntimeError(f"GPU_MEMORY_BELOW_24_GIB: {properties.total_memory}")
    load_started = time.monotonic()
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_root, dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True,
        trust_remote_code=True, attn_implementation="sdpa", low_cpu_mem_usage=True,
    )
    model.eval()
    if (
        int(model.config.num_hidden_layers) != 28 or int(model.config.num_attention_heads) != 28
        or int(model.config.num_key_value_heads) != 4 or int(model.config.hidden_size) // 28 != 128
    ):
        raise RuntimeError("LOADED_MODEL_ARCHITECTURE_MISMATCH")
    model_load_seconds = time.monotonic() - load_started

    gate_contexts = []
    for cell in sorted({(row["task"], row["method"]) for row in contexts}):
        gate_contexts.append(min((row for row in contexts if (row["task"], row["method"]) == cell), key=lambda row: row["cell_rank"]))
    gate_ids = {row["context_id"] for row in gate_contexts}
    ordered = gate_contexts + [row for row in contexts if row["context_id"] not in gate_ids]
    completed = []
    gate_passed = []
    run_started = time.monotonic()
    for sequence_index, context in enumerate(ordered, start=1):
        context_id = context["context_id"]
        name = safe_name(context_id)
        record_path = output / "records" / f"{name}.json"
        array_path = output / "derived" / f"{name}.npz"
        if args.resume and record_path.is_file() and array_path.is_file():
            existing = read_json(record_path)
            if existing.get("status") != "COMPLETE" or existing.get("protocol_v1_1_sha256") != PROTOCOL_SHA256:
                raise RuntimeError(f"INVALID_RESUME_RECORD: {context_id}")
            completed.append(context_id)
            if context_id in gate_ids and existing["hook_equivalence"]["status"] == "PASS":
                gate_passed.append(context_id)
            continue
        if context_id not in gate_ids and len(set(gate_passed)) != 10:
            raise RuntimeError("HOOK_EQUIVALENCE_10_OF_10_NOT_ESTABLISHED")
        key = (context["task"], context["method"], str(context["sample_id"]))
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        try:
            arrays, diagnostic, pages, equivalence, cache_shape_rows = run_context(
                model=model, context=context, annotation=annotations[key], matched=matched_map[context_id],
                token_ids=verified_tokens[context_id], gate=context_id in gate_ids,
            )
            atomic_npz(array_path, arrays)
            record = {
                "schema_version": "1.1", "status": "COMPLETE", "context_id": context_id,
                "task": context["task"], "method": context["method"], "sample_id": context["sample_id"],
                "prompt_sha256": context["prompt_sha256"], "token_ids_sha256": context["token_ids_sha256"],
                "annotation_sha256": context["annotation_sha256"], "protocol_v1_1_sha256": PROTOCOL_SHA256,
                "parent_protocol_sha256": PARENT_PROTOCOL_SHA256,
                "anchor_token_indices": context["anchor_schema"]["anchor_token_indices"],
                "matched_anchor_token_indices": matched_map[context_id]["pairwise_matched_anchor_token_indices"],
                "page_metadata": {str(size): rows for size, rows in pages.items()},
                "diagnostic_array_index": diagnostic, "array_path": str(array_path),
                "array_sha256": sha256_file(array_path), "hook_equivalence": equivalence,
                "cache_shapes": cache_shape_rows,
                "runtime_metadata": {
                    "transformers_version": transformers.__version__, "torch_version": torch.__version__,
                    "dtype": "bfloat16", "device_name": properties.name,
                    "gpu_memory_bytes": properties.total_memory,
                    "elapsed_seconds": time.monotonic() - started,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "model_load_seconds_job_level": model_load_seconds,
                },
                "generation": False, "new_predictions": False,
            }
            atomic_json(record_path, record)
            completed.append(context_id)
            if context_id in gate_ids:
                gate_passed.append(context_id)
            if len(set(gate_passed)) == 10 and not (output / "reports/hook_equivalence_gate.json").exists():
                atomic_json(output / "reports/hook_equivalence_gate.json", {
                    "HOOK_EQUIVALENCE_10_OF_10": "PASS", "context_ids": sorted(set(gate_passed)),
                    "remaining_contexts_authorized": True,
                })
            atomic_json(output / "progress/progress.json", {
                "status": "RUNNING", "completed_context_count": len(set(completed)),
                "expected_context_count": EXPECTED_CONTEXT_COUNT, "hook_equivalence_pass_count": len(set(gate_passed)),
                "last_context_id": context_id, "updated_at": datetime.now(timezone.utc).isoformat(),
            })
        except Exception as error:
            atomic_json(output / "reports/failures" / f"{name}.json", {
                "status": "FAILED_CLOSED", "context_id": context_id,
                "error_type": type(error).__name__, "error": str(error),
                "remaining_contexts_authorized": False,
            })
            atomic_json(output / "progress/progress.json", {
                "status": "FAILED_CLOSED", "completed_context_count": len(set(completed)),
                "expected_context_count": EXPECTED_CONTEXT_COUNT, "failed_context_id": context_id,
            })
            raise
    if len(set(completed)) != EXPECTED_CONTEXT_COUNT or len(set(gate_passed)) != EXPECTED_GATE_COUNT:
        raise RuntimeError("B2_COMPLETION_ACCOUNTING_FAILURE")
    summary = {
        "STAGE_C0_B_GPU_B2_RUNTIME_STATUS": "COMPLETE_PENDING_OFFLINE_VALIDATION",
        "CONTEXT_COUNT": EXPECTED_CONTEXT_COUNT, "HOOK_EQUIVALENCE_10_OF_10": "PASS",
        "GENERATION": False, "NEW_PREDICTIONS": False,
        "elapsed_seconds": time.monotonic() - run_started,
        "protocol_v1_1_sha256": PROTOCOL_SHA256, "b2_manifest_sha256": B2_MANIFEST_SHA256,
    }
    atomic_json(output / "reports/runtime_completion.json", summary)
    atomic_json(output / "progress/progress.json", {**summary, "completed_context_count": EXPECTED_CONTEXT_COUNT})
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .common import sha256_file


REQUIRED_GIST_SUFFIXES = ("gist_q_proj.weight", "gist_k_proj.weight", "gist_v_proj.weight")


def _incremental_training_evidence(
    checkpoint: Path,
    metadata: dict[str, Any],
    layers: int,
) -> tuple[int, dict[str, Any], str]:
    completed_updates = int(
        metadata.get("completed_updates", metadata.get("a3_completed_updates", 0))
    )
    summary = metadata.get("first_gradient_summary") or {}
    source = "extractor_config.json:metadata.first_gradient_summary"

    # Early A3 exception-recovery checkpoints omitted the already-recorded
    # first-gradient summary. Accept only the deterministic sidecar from the
    # same training run; new recovery checkpoints embed the summary directly.
    if not summary and metadata.get("stage") == "C2KV_LAMP_STAGE_A3":
        first_update = int(metadata.get("initial_update", 0)) + 1
        sidecar = checkpoint.parent / f"first_gradient_update_{first_update:06d}.json"
        if sidecar.is_file():
            with sidecar.open(encoding="utf-8") as handle:
                summary = json.load(handle)
            source = str(sidecar.resolve())

    expected_tensors = layers * 3 * 2 + 1
    allowed_zero = {
        f"model.layers.{layers - 1}.self_attn.gist_q_proj.weight",
        f"model.layers.{layers - 1}.self_attn.gist_q_proj.bias",
    }
    zero_gradient = set(summary.get("zero_gradient") or [])
    unreachable = list(summary.get("unreachable") or [])
    finite = bool(summary.get("finite"))
    trainable = int(summary.get("trainable_parameter_tensors", 0))
    reachable = int(summary.get("reachable_parameter_tensors", 0))
    nonzero = int(summary.get("nonzero_parameter_tensors", 0))
    gradient_ok = (
        finite
        and trainable == expected_tensors
        and reachable == expected_tensors
        and not unreachable
        and zero_gradient <= allowed_zero
        and nonzero + len(zero_gradient) == expected_tensors
    )
    evidence = {
        "completed_updates": completed_updates,
        "gradient_finite": finite,
        "trainable_parameter_tensors": trainable,
        "reachable_parameter_tensors": reachable,
        "nonzero_parameter_tensors": nonzero,
        "zero_gradient": sorted(zero_gradient),
        "allowed_zero_gradient": sorted(allowed_zero),
        "gradient_contract_ok": gradient_ok,
        "source": source,
        "training_manifest": metadata.get("manifest"),
    }
    return completed_updates, evidence, source


def _validate_incremental(
    checkpoint: Path,
    base_model_path: str | Path | None,
    expected_ratio: int,
) -> dict[str, Any]:
    from safetensors import safe_open

    result: dict[str, Any] = {
        "checkpoint_path": str(checkpoint.resolve()),
        "checkpoint_format": "c2kv-gist-incremental-v1",
        "status": "UNVERIFIED",
        "errors": [],
        "files": [],
    }
    config_path = checkpoint / "extractor_config.json"
    weights_path = checkpoint / "gist.safetensors"
    with config_path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    result["config"] = config
    required_files = [config_path, weights_path]
    for path in required_files:
        item = {"name": path.name, "exists": path.is_file()}
        if path.is_file():
            item.update({"bytes": path.stat().st_size, "sha256": sha256_file(path)})
        result["files"].append(item)
    if not weights_path.is_file():
        result["errors"].append("gist.safetensors is missing")
        return result
    with safe_open(weights_path, framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
    layers = int(config.get("num_hidden_layers", 0))
    required = {
        f"model.layers.{layer}.self_attn.gist_{name}_proj.{suffix}"
        for layer in range(layers)
        for name in ("q", "k", "v")
        for suffix in ("weight", "bias")
    } | {"model.gist_embed_tokens.weight"}
    missing = sorted(required - keys)
    result["weight_key_count"] = len(keys)
    result["missing_trained_keys"] = missing
    ratios = [int(value) for value in config.get("train_ratios", [])]
    result["r4_supported"] = expected_ratio in ratios and int(config.get("eval_ratio", -1)) == expected_ratio
    architecture_ok = config.get("model_type") == "qwen2" and "Qwen2ForCausalLM" in config.get("architectures", [])
    result["qwen2_5_architecture_compatible"] = architecture_ok
    identity_ok = True
    if base_model_path is not None:
        base_model = Path(base_model_path)
        config_match = (
            (base_model / "config.json").is_file()
            and config.get("base_config_sha256") == sha256_file(base_model / "config.json")
        )
        tokenizer_match = (
            (base_model / "tokenizer.json").is_file()
            and config.get("base_tokenizer_sha256") == sha256_file(base_model / "tokenizer.json")
        )
        identity_ok = config_match and tokenizer_match
        result["base_identity"] = {
            "base_model_path": str(base_model.resolve()),
            "config_match": config_match,
            "tokenizer_match": tokenizer_match,
        }
    metadata = config.get("metadata") or {}
    completed_updates, training_evidence, _ = _incremental_training_evidence(
        checkpoint, metadata, layers
    )
    training_ok = completed_updates > 0 and training_evidence["gradient_contract_ok"]
    result["training_evidence"] = training_evidence
    weights_hash_ok = config.get("weights_sha256") == sha256_file(weights_path)
    if missing:
        result["errors"].append(f"missing {len(missing)} required gist parameters")
    if not result["r4_supported"]:
        result["errors"].append("incremental checkpoint has no verified fixed-r=4 train/eval contract")
    if not architecture_ok:
        result["errors"].append("incremental checkpoint is not Qwen2ForCausalLM/qwen2")
    if not identity_ok:
        result["errors"].append("incremental checkpoint base identity does not match")
    if not training_ok:
        result["errors"].append("incremental checkpoint lacks real-update and finite-gradient evidence")
    if not weights_hash_ok:
        result["errors"].append("incremental checkpoint weights hash mismatch")
    if not result["errors"]:
        result["status"] = "VERIFIED"
    return result


def _weight_index(checkpoint: Path) -> tuple[dict[str, str], Path | None]:
    index_path = checkpoint / "model.safetensors.index.json"
    if index_path.exists():
        with index_path.open(encoding="utf-8") as handle:
            return json.load(handle).get("weight_map", {}), index_path
    single = checkpoint / "model.safetensors"
    if single.exists():
        from safetensors import safe_open

        with safe_open(single, framework="pt", device="cpu") as handle:
            return {key: single.name for key in handle.keys()}, None
    return {}, None


def validate_trained_extractor(
    checkpoint_path: str | Path,
    expected_layers: int = 28,
    base_model_path: str | Path | None = None,
    expected_ratio: int = 4,
) -> dict[str, Any]:
    checkpoint = Path(checkpoint_path)
    result: dict[str, Any] = {
        "checkpoint_path": str(checkpoint.resolve()) if checkpoint.exists() else str(checkpoint),
        "status": "MISSING",
        "errors": [],
        "files": [],
    }
    if not checkpoint.is_dir():
        result["errors"].append("checkpoint directory does not exist")
        return result
    if (checkpoint / "extractor_config.json").is_file():
        return _validate_incremental(checkpoint, base_model_path, expected_ratio)
    config_path = checkpoint / "config.json"
    if not config_path.exists():
        result["status"] = "UNVERIFIED"
        result["errors"].append("config.json is missing")
        return result
    with config_path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    result["config"] = {key: config.get(key) for key in (
        "architectures", "model_type", "_name_or_path", "gist_type", "gist_param",
        "gist_residual_type", "gist_extra_embed_num", "gist_token_id", "num_hidden_layers",
        "num_key_value_heads", "head_dim", "hidden_size", "torch_dtype",
    )}
    weight_map, index_path = _weight_index(checkpoint)
    result["weight_key_count"] = len(weight_map)
    if not weight_map:
        result["status"] = "UNVERIFIED"
        result["errors"].append("no safetensors weight map found")
        return result
    missing = []
    for layer in range(expected_layers):
        for suffix in REQUIRED_GIST_SUFFIXES:
            key = f"model.layers.{layer}.self_attn.{suffix}"
            if key not in weight_map:
                missing.append(key)
    embed_keys = [key for key in weight_map if key.endswith("gist_embed_tokens.weight")]
    if not embed_keys:
        missing.append("model.gist_embed_tokens.weight")
    result["missing_trained_keys"] = missing
    referenced = sorted(set(weight_map.values()))
    for filename in referenced:
        path = checkpoint / filename
        item = {"name": filename, "exists": path.is_file()}
        if path.is_file():
            item.update({"bytes": path.stat().st_size, "sha256": sha256_file(path)})
        result["files"].append(item)
    if index_path:
        result["index_sha256"] = sha256_file(index_path)
    gist_type = config.get("gist_type")
    ratio_ok = gist_type == f"interleave-{expected_ratio}" or gist_type == "dynamic-interleave"
    result["r4_supported"] = ratio_ok
    architecture_ok = config.get("architectures") == ["Qwen2ForCausalLM"] and config.get("model_type") == "qwen2"
    result["qwen2_5_architecture_compatible"] = architecture_ok
    identity_ok = True
    if base_model_path is not None:
        base_model = Path(base_model_path)
        base_config_path = base_model / "config.json"
        base_tokenizer_path = base_model / "tokenizer.json"
        checkpoint_tokenizer_path = checkpoint / "tokenizer.json"
        if not base_config_path.is_file() or not base_tokenizer_path.is_file() or not checkpoint_tokenizer_path.is_file():
            identity_ok = False
            result["errors"].append("base/checkpoint config or tokenizer.json is missing")
        else:
            with base_config_path.open(encoding="utf-8") as handle:
                base_config = json.load(handle)
            identity_fields = (
                "model_type", "hidden_size", "num_hidden_layers", "num_attention_heads",
                "num_key_value_heads", "max_position_embeddings", "rope_theta", "vocab_size",
            )
            mismatches = {
                key: {"checkpoint": config.get(key), "base": base_config.get(key)}
                for key in identity_fields if config.get(key) != base_config.get(key)
            }
            tokenizer_match = sha256_file(checkpoint_tokenizer_path) == sha256_file(base_tokenizer_path)
            identity_ok = not mismatches and tokenizer_match
            result["base_identity"] = {
                "base_model_path": str(base_model.resolve()),
                "config_mismatches": mismatches,
                "tokenizer_sha256": sha256_file(checkpoint_tokenizer_path),
                "base_tokenizer_sha256": sha256_file(base_tokenizer_path),
                "tokenizer_match": tokenizer_match,
            }
            if not identity_ok:
                result["errors"].append("checkpoint architecture/tokenizer identity differs from the base model")
    files_ok = all(item["exists"] and item.get("bytes", 0) > 0 for item in result["files"])
    if missing or not ratio_ok or not architecture_ok or not files_ok or not identity_ok:
        result["status"] = "INCOMPATIBLE"
        if missing:
            result["errors"].append(f"missing {len(missing)} required trained gist parameters")
        if not ratio_ok:
            result["errors"].append(f"gist_type {gist_type!r} has no verified r=4 contract")
        if not architecture_ok:
            result["errors"].append("checkpoint is not a Qwen2ForCausalLM/Qwen2 checkpoint")
        if not files_ok:
            result["errors"].append("one or more referenced weight shards are missing or empty")
        return result
    result["status"] = "VERIFIED"
    return result

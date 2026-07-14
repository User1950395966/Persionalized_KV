"""Debug Qwen2.5 attention and past_key_values shapes with a real forward pass."""
from __future__ import annotations

import argparse

import torch

from src.utils.io import ensure_dir, read_yaml, write_json


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp_first_round.yaml")
    ap.add_argument("--prompt", default="Hello, please answer briefly.")
    ap.add_argument("--output", default="outputs/debug/qwen_attention_shapes.json")
    return ap.parse_args()


def _dtype(name: str):
    name = str(name).lower()
    if name == "bfloat16":
        return torch.bfloat16
    if name in {"float16", "fp16"}:
        return torch.float16
    return torch.float32


def _cache_layers(past_key_values):
    if hasattr(past_key_values, "to_legacy_cache"):
        past_key_values = past_key_values.to_legacy_cache()
    elif hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        return list(zip(past_key_values.key_cache, past_key_values.value_cache))
    return list(past_key_values)


def _shape(x):
    return list(x.shape) if x is not None else None


def _load_model(path: str, model_cfg: dict):
    from transformers import AutoModelForCausalLM

    kwargs = {
        "torch_dtype": _dtype(model_cfg.get("dtype", "bfloat16")),
        "device_map": model_cfg.get("device_map", "auto"),
        "local_files_only": True,
        "trust_remote_code": True,
    }
    attn_impl = model_cfg.get("attn_implementation", "eager")
    if attn_impl:
        kwargs["attn_implementation"] = attn_impl
    try:
        return AutoModelForCausalLM.from_pretrained(path, **kwargs)
    except TypeError:
        kwargs.pop("attn_implementation", None)
        return AutoModelForCausalLM.from_pretrained(path, **kwargs)


def main():
    from transformers import AutoTokenizer

    args = parse_args()
    cfg = read_yaml(args.config)
    model_cfg = cfg.get("model", {})
    path = model_cfg.get("path") or model_cfg.get("model_path")
    if not path:
        raise ValueError("model.path is required")

    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=True)
    model = _load_model(path, model_cfg)
    model.eval()

    enc = tok(args.prompt, return_tensors="pt").to(next(model.parameters()).device)
    with torch.no_grad():
        out = model(**enc, use_cache=True, output_attentions=True, return_dict=True)

    attentions = out.attentions
    attn0 = attentions[0] if attentions and attentions[0] is not None else None
    layers = _cache_layers(out.past_key_values)
    key0, value0 = layers[0][0], layers[0][1]

    cfg_obj = model.config
    num_heads = int(getattr(cfg_obj, "num_attention_heads", 0) or 0)
    num_kv_heads = int(getattr(cfg_obj, "num_key_value_heads", num_heads) or num_heads)
    if num_kv_heads == num_heads:
        layout = "MHA"
    elif num_kv_heads == 1:
        layout = "MQA"
    elif num_kv_heads < num_heads:
        layout = "GQA"
    else:
        layout = "unknown"

    info = {
        "model_path": path,
        "attn_implementation": model_cfg.get("attn_implementation", "eager"),
        "num_layers": len(layers),
        "config_num_layers": getattr(cfg_obj, "num_hidden_layers", None),
        "num_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "num_key_value_groups": (num_heads // num_kv_heads) if num_heads and num_kv_heads else None,
        "gqa_mqa_layout": layout,
        "attention_shape": _shape(attn0),
        "past_key_values_shape": {
            "num_layers": len(layers),
            "per_layer_key_value_shapes": [[_shape(layer[0]), _shape(layer[1])] for layer in layers],
        },
        "key_shape": _shape(key0),
        "value_shape": _shape(value0),
        "hidden_size": getattr(cfg_obj, "hidden_size", None),
        "seq_dim": -2,
        "kv_seq_len": int(key0.shape[-2]),
        "attention_key_len": int(attn0.shape[-1]) if attn0 is not None else None,
    }
    ensure_dir("outputs/debug")
    write_json(args.output, info)
    for k, v in info.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()

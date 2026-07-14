"""Debug H2O keep logic on one LaMP sample with a small KV budget."""
from __future__ import annotations

import argparse
import json
import os

import torch

from src.data.lamp_loader import build_prompt, load_lamp_samples, normalize_task
from src.kv.base_cache import past_key_value_layers
from src.kv.h2o import H2OPolicy
from src.models.hf_lm_wrapper import HFLMWrapper
from src.utils.io import ensure_dir, read_yaml, write_json
from src.utils.seed import set_seed


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp_first_round.yaml")
    ap.add_argument("--kv_budget", type=int, default=64)
    ap.add_argument("--max_steps", type=int, default=16)
    ap.add_argument("--json_output", default="outputs/debug/h2o_debug.json")
    ap.add_argument("--log_output", default="outputs/debug/h2o_debug.log")
    return ap.parse_args()


def top_heavy(policy: H2OPolicy, n: int = 10):
    items = sorted(policy.score_by_position.items(), key=lambda x: x[1], reverse=True)[:n]
    return [{"position": int(p), "score": round(float(s), 6)} for p, s in items]


def _shape(x):
    return list(x.shape) if x is not None else None


def _attention_shape(attentions):
    if not attentions:
        return None
    first = attentions[0]
    return _shape(first) if first is not None else None


def _record(step: int, policy: H2OPolicy, past_key_values, attentions):
    dbg = policy.last_debug or {}
    layers = past_key_value_layers(past_key_values)
    key = layers[0][0]
    value = layers[0][1]
    heavy = list(dbg.get("heavy_indices", []))
    recent = list(dbg.get("recent_indices", []))
    cache_seq_len = int(key.shape[-2])
    return {
        "step": step,
        "cache_seq_len": cache_seq_len,
        "pre_prune_cache_seq_len": dbg.get("pre_prune_cache_seq_len", dbg.get("current_cache_len")),
        "kv_budget": int(policy.kv_budget),
        "budget_satisfied": cache_seq_len <= int(policy.kv_budget),
        "num_heavy": len(heavy),
        "num_recent": len(recent),
        "heavy_indices": heavy,
        "recent_indices": recent,
        "keep_indices": list(dbg.get("keep_indices", [])),
        "num_kept_tokens": dbg.get("num_kept_tokens", cache_seq_len),
        "num_evicted_tokens": dbg.get("num_evicted_tokens", 0),
        "key_shape": _shape(key),
        "value_shape": _shape(value),
        "attention_shape": _attention_shape(attentions),
        "top10_heavy_hitter_positions": top_heavy(policy),
    }


def _line(row: dict) -> str:
    return (
        f"step={row['step']} pre_prune_cache_seq_len={row['pre_prune_cache_seq_len']} "
        f"cache_seq_len={row['cache_seq_len']} kv_budget={row['kv_budget']} "
        f"num_heavy={row['num_heavy']} num_recent={row['num_recent']} "
        f"num_kept_tokens={row['num_kept_tokens']} num_evicted_tokens={row['num_evicted_tokens']} "
        f"budget_satisfied={row['budget_satisfied']} key_shape={row['key_shape']} "
        f"value_shape={row['value_shape']} attention_shape={row['attention_shape']} "
        f"keep_indices={row['keep_indices']}"
    )


def main():
    args = parse_args()
    cfg = read_yaml(args.config)
    set_seed(int(cfg.get("runtime", {}).get("seed", 42)))
    task = normalize_task(cfg.get("data", {}).get("task", "LaMP-2"))
    sample = load_lamp_samples({**cfg.get("data", {}), "max_samples": 1})[0]
    prompt = build_prompt(
        sample,
        task,
        int(cfg.get("prompt", {}).get("max_profile_tokens", 2048)),
        selector="full_profile",
    )
    model_cfg = dict(cfg.get("model", {}))
    model_cfg["max_new_tokens"] = args.max_steps
    wrapper = HFLMWrapper(model_cfg)
    policy = H2OPolicy(kv_budget=args.kv_budget, heavy_ratio=0.5, recent_ratio=0.5)
    policy.expected_num_layers = wrapper.expected_num_layers
    policy.reset()

    rows = []
    log_lines = []
    enc = wrapper._encode_prompt(prompt)
    input_ids = enc["input_ids"]
    with torch.no_grad():
        out = wrapper.model(
            input_ids=input_ids,
            attention_mask=enc.get("attention_mask"),
            use_cache=True,
            output_attentions=True,
            return_dict=True,
        )
        past = policy.compress_prefill(out.past_key_values, attentions=out.attentions, input_ids=input_ids)
        next_token = wrapper._sample_next(out.logits)
        row = _record(0, policy, past, out.attentions)
        rows.append(row)
        log_lines.append(_line(row))
        print(log_lines[-1])

        for step in range(1, args.max_steps + 1):
            dec = wrapper.model(
                input_ids=next_token,
                past_key_values=past,
                use_cache=True,
                output_attentions=True,
                return_dict=True,
            )
            past = policy.update_decode(dec.past_key_values, attentions=dec.attentions, input_ids=next_token, step=step)
            next_token = wrapper._sample_next(dec.logits)
            row = _record(step, policy, past, dec.attentions)
            rows.append(row)
            log_lines.append(_line(row))
            print(log_lines[-1])

    summary = {
        "config": args.config,
        "task": task,
        "sample_id": sample.get("id"),
        "kv_budget": int(args.kv_budget),
        "max_steps": int(args.max_steps),
        "expected_num_layers": wrapper.expected_num_layers,
        "observed_pruning": any((r.get("num_evicted_tokens") or 0) > 0 for r in rows),
        "budget_satisfied_all": all(r.get("budget_satisfied") for r in rows),
        "records": rows,
    }
    ensure_dir(os.path.dirname(args.json_output) or ".")
    write_json(args.json_output, summary)
    with open(args.log_output, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")
    print(json.dumps({"json_output": args.json_output, "log_output": args.log_output}, ensure_ascii=False))


if __name__ == "__main__":
    main()

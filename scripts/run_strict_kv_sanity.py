"""Run CPU synthetic checks for strict KV candidate state machines."""
from __future__ import annotations

import argparse
import os
import sys
import traceback
from typing import Callable, Dict, List

import torch

from src.kv import build_kv_policy, kv_policy_metadata
from src.kv.strict_h2o import StrictH2OIntegrationError, gather_kv_by_head
from src.kv.strict_streamingllm import StrictStreamingLLMIntegrationError
from src.utils.io import ensure_dir, read_yaml, timestamp_id, write_json


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run synthetic strict-KV candidate sanity checks.")
    parser.add_argument("--config", default="configs/kv_strict/strict_kv_sanity.yaml")
    parser.add_argument("--run_id", default=None)
    parser.add_argument("--output_dir", default=None)
    return parser.parse_args(argv)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _streaming_checks(cfg: dict) -> dict:
    policy = build_kv_policy(cfg["method"], cfg)
    short = policy.plan(int(cfg["short_length"]))
    long = policy.plan(int(cfg["long_length"]))

    _require(short.source_indices == tuple(range(int(cfg["short_length"]))), "short cache changed")
    expected_recent = tuple(range(int(cfg["long_length"]) - policy.recent_size, int(cfg["long_length"])))
    _require(long.source_indices[: policy.sink_size] == tuple(range(policy.sink_size)), "sink dropped")
    _require(long.source_indices[-policy.recent_size :] == expected_recent, "recent window dropped")
    _require(long.target_position_ids == tuple(range(long.retained_length)), "positions are not cache-relative")
    _require(long.retained_length <= policy.kv_budget, "StreamingLLM candidate exceeded budget")

    for total_seen in range(policy.kv_budget + 1, int(cfg["repeated_roll_end"])):
        plan = policy.plan(total_seen)
        _require(plan.source_indices[: policy.sink_size] == tuple(range(policy.sink_size)), "rolling sink dropped")
        _require(
            plan.source_indices[-policy.recent_size :] == tuple(range(total_seen - policy.recent_size, total_seen)),
            "rolling recent token dropped",
        )
        _require(plan.target_position_ids == tuple(range(plan.retained_length)), "rolling position drift")

    guard_pass = False
    try:
        policy.assert_runtime_capabilities(
            pre_rope_key_cache=False,
            rolling_rope_reapplication=True,
            explicit_cache_relative_positions=True,
            custom_generation_loop=True,
        )
    except StrictStreamingLLMIntegrationError:
        guard_pass = True
    _require(guard_pass, "missing pre-RoPE support did not fail loudly")

    generic_path_blocked = False
    try:
        policy.compress_prefill(None)
    except StrictStreamingLLMIntegrationError:
        generic_path_blocked = True
    _require(generic_path_blocked, "generic post-RoPE cache path was not blocked")

    strict_name_blocked = False
    try:
        build_kv_policy("strict_streamingllm", cfg)
    except ValueError:
        strict_name_blocked = True
    _require(strict_name_blocked, "paper-final strict StreamingLLM name is enabled")

    return {
        "status": "PASS",
        "method": policy.method,
        "paper_final_ready": policy.paper_final_ready,
        "short_plan": short.to_dict(),
        "long_plan": long.to_dict(),
        "runtime_guard_pass": guard_pass,
        "generic_path_blocked": generic_path_blocked,
        "paper_final_name_blocked": strict_name_blocked,
        "metadata": kv_policy_metadata(policy.method),
    }


def _synthetic_prefill_scores(layers: int, heads: int, sequence: int, recent_budget: int) -> torch.Tensor:
    candidate_count = sequence - recent_budget
    if candidate_count < 2:
        raise ValueError("synthetic H2O prefill needs at least two heavy candidates")
    scores = torch.full((layers, heads, sequence), 0.05, dtype=torch.float32)
    for layer in range(layers):
        for head in range(heads):
            scores[layer, head, :candidate_count] = torch.linspace(0.2, 0.8, candidate_count)
            peak = (layer * heads + head) % candidate_count
            scores[layer, head, peak] += 4.0
            second = (peak + 2) % candidate_count
            scores[layer, head, second] += 2.0
    return scores


def _h2o_checks(cfg: dict) -> dict:
    policy = build_kv_policy(cfg["method"], cfg)
    layers = int(cfg["num_layers"])
    heads = int(cfg["num_kv_heads"])
    prefill_length = int(cfg["prefill_length"])

    square_input_blocked = False
    try:
        policy.initialize_prefill(torch.ones(layers, heads, prefill_length, prefill_length))
    except StrictH2OIntegrationError:
        square_input_blocked = True
    _require(square_input_blocked, "full square attention input was accepted")

    prefill_scores = _synthetic_prefill_scores(layers, heads, prefill_length, policy.recent_budget)
    policy.initialize_prefill(prefill_scores)
    initial_indices = policy.retained_indices().tolist()
    unique_head_layouts = {
        tuple(initial_indices[layer][head])
        for layer in range(layers)
        for head in range(heads)
    }
    _require(len(unique_head_layouts) > 1, "H2O selections are unexpectedly shared across all layers/heads")
    policy.validate_state()

    decode_trace = []
    for step in range(int(cfg["decode_steps"])):
        new_position = prefill_length + step
        before = policy.retained_indices().clone()
        key_length = int(before.shape[-1]) + 1
        decode_scores = torch.empty(layers, heads, key_length, dtype=torch.float32)
        for layer in range(layers):
            for head in range(heads):
                vector = torch.linspace(0.03, 0.15, key_length)
                vector[(layer + head + step) % (key_length - 1)] += 0.7
                decode_scores[layer, head] = vector
        policy.update_from_decode_scores(new_position, decode_scores)
        after = policy.retained_indices()
        expected_recent = list(range(new_position - policy.recent_budget + 1, new_position + 1))
        per_head_evictions = []
        for layer in range(layers):
            for head in range(heads):
                _require(after[layer, head, -policy.recent_budget :].tolist() == expected_recent, "recent token dropped")
                evicted = set(before[layer, head].tolist() + [new_position]) - set(after[layer, head].tolist())
                _require(len(evicted) == 1, "strict H2O did not evict exactly one item")
                per_head_evictions.append({
                    "layer": layer,
                    "kv_head": head,
                    "evicted": sorted(evicted),
                })
        policy.validate_state()
        decode_trace.append({
            "new_position": new_position,
            "retained_indices": after.tolist(),
            "evictions": per_head_evictions,
        })

    key = torch.arange(heads * 6, dtype=torch.float32).reshape(1, heads, 6, 1)
    value = key + 100.0
    gather_indices = torch.stack([
        torch.tensor([(head + offset) % 6 for offset in range(3)], dtype=torch.long)
        for head in range(heads)
    ])
    gathered_key, gathered_value = gather_kv_by_head(key, value, gather_indices)
    _require(tuple(gathered_key.shape) == (1, heads, 3, 1), "per-head key gather shape mismatch")
    _require(tuple(gathered_value.shape) == tuple(gathered_key.shape), "per-head value gather shape mismatch")

    runtime_guard_pass = False
    try:
        policy.assert_runtime_capabilities(
            reduced_attention_collector=True,
            per_head_cache_gather=True,
            monotonic_absolute_positions=True,
            same_backend_fullkv_reference=False,
            custom_generation_loop=True,
        )
    except StrictH2OIntegrationError:
        runtime_guard_pass = True
    _require(runtime_guard_pass, "missing same-backend reference did not fail loudly")

    strict_name_blocked = False
    try:
        build_kv_policy("strict_h2o", cfg)
    except ValueError:
        strict_name_blocked = True
    _require(strict_name_blocked, "paper-final strict H2O name is enabled")

    return {
        "status": "PASS",
        "method": policy.method,
        "paper_final_ready": policy.paper_final_ready,
        "initial_indices": initial_indices,
        "layer_head_layout_count": len(unique_head_layouts),
        "decode_trace": decode_trace,
        "state_validation": policy.validate_state(),
        "square_attention_input_blocked": square_input_blocked,
        "runtime_guard_pass": runtime_guard_pass,
        "paper_final_name_blocked": strict_name_blocked,
        "per_head_gather_indices": gather_indices.tolist(),
        "metadata": kv_policy_metadata(policy.method),
    }


def _run_check(name: str, callback: Callable[[], dict]) -> dict:
    try:
        result = callback()
        return {"name": name, **result}
    except Exception as exc:
        return {
            "name": name,
            "status": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }


def _write_markdown(path: str, report: dict) -> None:
    lines: List[str] = [
        "# Strict KV Candidate Sanity",
        "",
        f"- Status: **{report['status']}**",
        f"- Strict reproduction status: **{report['strict_reproduction_status']}**",
        f"- Mode: `{report['mode']}`",
        f"- Paper-final strict names enabled: `{report['paper_final_strict_names_enabled']}`",
        f"- LaMP generation executed: `{report['lamp_generation_executed']}`",
        "",
    ]
    for check in report["checks"]:
        lines.extend([
            f"## {check['name']}",
            "",
            f"- Status: **{check['status']}**",
            f"- Method: `{check.get('method', '')}`",
            f"- Paper-final ready: `{check.get('paper_final_ready', False)}`",
        ])
        if check.get("error"):
            lines.append(f"- Error: `{check['error']}`")
        lines.append("")
    lines.extend([
        "## Interpretation",
        "",
        "PASS means the synthetic candidate state and fail-loud guards satisfy the implemented checks.",
        "It does not mean strict StreamingLLM or strict H2O model integration is complete.",
        "No LaMP score should be reported from this sanity stage.",
        "",
    ])
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = read_yaml(args.config)
    run_id = args.run_id or timestamp_id()
    output_dir = args.output_dir or f"{cfg.get('output_root', 'outputs/strict_kv_sanity')}_{run_id}"
    ensure_dir(output_dir)

    checks = [
        _run_check("StreamingLLM strict candidate", lambda: _streaming_checks(cfg["streamingllm"])),
        _run_check("H2O strict candidate", lambda: _h2o_checks(cfg["h2o"])),
    ]
    status = "PASS" if all(check["status"] == "PASS" for check in checks) else "FAIL"
    report = {
        "status": status,
        "strict_reproduction_status": "NOT_READY",
        "mode": cfg.get("mode"),
        "paper_final_strict_names_enabled": bool(cfg.get("paper_final_strict_names_enabled", False)),
        "lamp_generation_executed": False,
        "checks": checks,
        "qwen_target": cfg.get("qwen_target"),
        "backend_comparability": cfg.get("backend_comparability"),
        "next_required_stage": "Qwen model-level attention/cache integration and same-backend calibration",
    }
    report_path = os.path.join(output_dir, "strict_kv_sanity.json")
    markdown_path = os.path.join(output_dir, "strict_kv_sanity.md")
    manifest_path = os.path.join(output_dir, "run_manifest.json")
    write_json(report_path, report)
    _write_markdown(markdown_path, report)
    write_json(manifest_path, {
        "run_name": cfg.get("run_name"),
        "run_id": run_id,
        "status": status,
        "strict_reproduction_status": "NOT_READY",
        "config": os.path.abspath(args.config),
        "output_dir": os.path.abspath(output_dir),
        "outputs": {
            "json": os.path.abspath(report_path),
            "markdown": os.path.abspath(markdown_path),
        },
        "large_lamp_job_submitted": False,
        "lamp_generation_executed": False,
    })
    print(f"status={status}")
    print(f"output_dir={os.path.abspath(output_dir)}")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())

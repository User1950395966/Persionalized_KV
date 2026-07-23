"""Run a bounded long-context integrity validation for streamingllm_strict_candidate."""
from __future__ import annotations

import argparse
import math
import os
import sys
import traceback

import torch

from src.kv.strict_backend.cache_state import STREAMINGLLM_STRICT_CANDIDATE
from src.kv.strict_backend.generation_loop import StrictQwenGenerationBackend, encode_chat_prompt
from src.utils.io import ensure_dir, read_yaml, timestamp_id, write_json
from src.utils.seed import set_seed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run strict StreamingLLM targeted long-context validation.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args(argv)


def _dtype(name: str):
    value = str(name or "bfloat16").lower()
    if value == "bfloat16":
        return torch.bfloat16
    if value in {"float16", "fp16"}:
        return torch.float16
    if value in {"float32", "fp32"}:
        return torch.float32
    raise ValueError(f"unsupported dtype: {name}")


def _build_prompt(tokenizer, target_tokens: int) -> tuple[str, int]:
    prompt = "Validate strict StreamingLLM rolling RoPE positions on a deterministic long context."
    filler = " stable sink recent cache logical position validation token"
    while True:
        encoded = encode_chat_prompt(tokenizer, prompt, torch.device("cpu"))
        count = int(encoded["input_ids"].shape[-1])
        if count >= int(target_tokens):
            return prompt, count
        prompt += filler


def _check_trace(trace: list[dict], *, prompt_tokens: int, budget: int, sink_size: int, recent_size: int, generated_tokens: int) -> tuple[dict, list[dict]]:
    failures = []
    compressed_trace = [row for row in trace if row.get("retained_positions") is not None]
    for row in compressed_trace:
        logical = int(row["logical_position"])
        retained = [int(value) for value in row["retained_positions"]]
        expected_sinks = list(range(min(sink_size, logical + 1)))
        expected_recent = list(range(logical + 1 - min(recent_size, logical + 1), logical + 1))
        if int(row["physical_length_after"]) > budget:
            failures.append({"logical_position": logical, "error": "cache_exceeds_budget"})
        if not set(expected_sinks).issubset(retained):
            failures.append({"logical_position": logical, "error": "sink_missing"})
        if not set(expected_recent).issubset(retained):
            failures.append({"logical_position": logical, "error": "recent_missing"})
        if len(retained) != len(set(retained)):
            failures.append({"logical_position": logical, "error": "duplicate_logical_position"})
        if [int(value) for value in row["recent_positions"]] != sorted(int(value) for value in row["recent_positions"]):
            failures.append({"logical_position": logical, "error": "non_monotonic_recent_positions"})
        if not bool(row.get("position_metadata_synchronized")):
            failures.append({"logical_position": logical, "error": "position_metadata_not_synchronized"})
    checkpoints = []
    for row in compressed_trace:
        logical = int(row["logical_position"])
        decode_offset = logical - int(prompt_tokens) + 1
        if decode_offset > 0 and (decode_offset % 16 == 0 or decode_offset == max(1, generated_tokens - 1)):
            checkpoints.append({
                "decode_cache_step": decode_offset,
                "logical_position": logical,
                "cache_length": row["physical_length_after"],
                "retained_positions": row["retained_positions"],
                "sink_positions": row["sink_positions"],
                "recent_positions": row["recent_positions"],
                "evicted": row["evicted"],
            })
    return {"failures": failures, "checkpoints": checkpoints}, failures


def _write_markdown(path: str, report: dict) -> None:
    lines = [
        "# Strict StreamingLLM Long-Context Validation",
        "",
        f"- Status: **{report.get('status')}**",
        f"- Prompt tokens: `{report.get('prompt_tokens')}`",
        f"- Generated tokens: `{report.get('generated_tokens')}`",
        f"- KV budget: `{report.get('kv_budget')}`",
        f"- Eviction steps: `{report.get('eviction_step_count')}`",
        f"- Sink retention: `{report.get('sink_retention_rate')}`",
        f"- Recent retention: `{report.get('recent_retention_rate')}`",
        f"- Peak CUDA allocated MB: `{report.get('peak_cuda_allocated_mb')}`",
        f"- Peak CUDA reserved MB: `{report.get('peak_cuda_reserved_mb')}`",
        "",
        "This is a long-context integrity validation, not a paper-final performance result.",
        "",
        "## Failures",
        "",
    ]
    failures = report.get('failed_items') or []
    if failures:
        lines.extend(f"- {item}" for item in failures)
    else:
        lines.append("- None")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = read_yaml(args.config)
    run_id = args.run_id or timestamp_id()
    output_root = cfg.get("output_root", "outputs/strict_streamingllm_long_context")
    output_dir = os.path.abspath(args.output_dir or f"{output_root}_{run_id}")
    ensure_dir(output_dir)
    report_path = os.path.join(output_dir, "strict_streamingllm_long_context.json")
    markdown_path = os.path.join(output_dir, "strict_streamingllm_long_context.md")
    manifest_path = os.path.join(output_dir, "run_manifest.json")
    report = {"status": "STREAMING_LONG_FAILED", "failed_items": []}
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        set_seed(int(cfg.get("seed", 42)))
        model_cfg = dict(cfg["model"])
        generation = dict(cfg["generation"])
        strict_cfg = dict(cfg["strict_backend"])
        validation = dict(cfg["validation"])
        tokenizer = AutoTokenizer.from_pretrained(model_cfg["path"], local_files_only=True, trust_remote_code=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_cfg["path"],
            torch_dtype=_dtype(model_cfg.get("dtype", "bfloat16")),
            device_map=model_cfg.get("device_map", "auto"),
            attn_implementation="sdpa",
            local_files_only=True,
            trust_remote_code=True,
        ).eval()
        backend_name = str(getattr(model.config, "_attn_implementation", "")).lower()
        if backend_name != "sdpa":
            raise RuntimeError(f"validation requires SDPA, got {backend_name}")
        prompt, prompt_tokens = _build_prompt(tokenizer, int(validation["minimum_prompt_tokens"]))
        backend = StrictQwenGenerationBackend(
            model,
            tokenizer,
            max_new_tokens=int(generation["max_new_tokens"]),
            top_k=int(generation.get("top_k_logits", 5)),
            stop_on_eos=False,
        )
        result = backend.generate(
            prompt,
            STREAMINGLLM_STRICT_CANDIDATE,
            kv_budget=int(strict_cfg["kv_budget"]),
            sink_size=int(strict_cfg["sink_size"]),
        )
        snapshot = result.cache_snapshot
        trace = list(snapshot.get("position_trace") or [])
        trace_report, trace_failures = _check_trace(
            trace,
            prompt_tokens=int(result.runtime_stats["prompt_tokens"]),
            budget=int(strict_cfg["kv_budget"]),
            sink_size=int(strict_cfg["sink_size"]),
            recent_size=int(strict_cfg["kv_budget"]) - int(strict_cfg["sink_size"]),
            generated_tokens=len(result.generated_token_ids),
        )
        generated = len(result.generated_token_ids)
        step_memory = [row.get("peak_cuda_allocated_mb") for row in result.generation_steps if row.get("peak_cuda_allocated_mb") is not None]
        memory_growth = None if len(step_memory) < 2 else float(step_memory[-1]) - float(step_memory[0])
        finite_logits = all(all(math.isfinite(float(item["logit"])) for item in row.get("top_k_logits") or []) for row in result.generation_steps)
        failures = list(trace_failures)
        if generated < int(validation["minimum_generated_tokens"]):
            failures.append({"error": "insufficient_generated_tokens", "actual": generated})
        if bool(validation.get("require_multi_eviction", True)) and int(snapshot.get("eviction_step_count", 0)) < 2:
            failures.append({"error": "insufficient_rolling_evictions", "actual": snapshot.get("eviction_step_count")})
        if result.policy_checks.get("sink_retention_rate") != 1.0 or result.policy_checks.get("recent_retention_rate") != 1.0:
            failures.append({"error": "sink_or_recent_retention_failed"})
        if not bool(result.policy_checks.get("position_plan_valid")) or not bool(result.policy_checks.get("cache_length_within_budget")):
            failures.append({"error": "position_or_budget_check_failed"})
        if not finite_logits:
            failures.append({"error": "nonfinite_generation_logits"})
        report = {
            "status": "STREAMING_LONG_PASS" if not failures else "STREAMING_LONG_FAILED",
            "run_id": run_id,
            "output_dir": output_dir,
            "prompt": prompt,
            "prompt_tokens": int(result.runtime_stats["prompt_tokens"]),
            "generated_tokens": generated,
            "generated_token_ids": result.generated_token_ids,
            "kv_budget": int(strict_cfg["kv_budget"]),
            "sink_size": int(strict_cfg["sink_size"]),
            "recent_size": int(strict_cfg["kv_budget"]) - int(strict_cfg["sink_size"]),
            "initial_cache_length": 0,
            "final_cache_length": snapshot.get("retained_length"),
            "peak_cache_length": max([row.get("physical_length_after", 0) for row in trace], default=0),
            "eviction_count": snapshot.get("eviction_count"),
            "eviction_step_count": snapshot.get("eviction_step_count"),
            "first_eviction_step": next((row.get("logical_position") for row in trace if int(row.get("evicted", 0)) > 0), None),
            "sink_retention_rate": result.policy_checks.get("sink_retention_rate"),
            "recent_retention_rate": result.policy_checks.get("recent_retention_rate"),
            "position_plan_valid": result.policy_checks.get("position_plan_valid"),
            "cache_length_within_budget": result.policy_checks.get("cache_length_within_budget"),
            "tokenizer_attention_mask_shape": result.runtime_stats.get("tokenizer_attention_mask_shape"),
            "model_attention_mask_mode": "implicit_tokenwise_causal_none",
            "trace_checkpoints": trace_report["checkpoints"],
            "trace_failure_count": len(trace_failures),
            "peak_cuda_allocated_mb": result.runtime_stats.get("peak_cuda_allocated_mb"),
            "peak_cuda_reserved_mb": result.runtime_stats.get("peak_cuda_reserved_mb"),
            "memory_growth_mb_first_to_last_generation_step": memory_growth,
            "generation_step_memory": step_memory,
            "elapsed_seconds": result.runtime_stats.get("latency_seconds"),
            "tokens_per_second": result.runtime_stats.get("tokens_per_second"),
            "model": {"path": model_cfg["path"], "attention_backend": backend_name},
            "pre_rope_key_cache": True,
            "rolling_rope_reapplication": True,
            "formal_strict_names_unlocked": False,
            "strict_reproduction_ready": False,
            "failed_items": failures,
        }
    except Exception as exc:
        report = {
            "status": "STREAMING_LONG_FAILED",
            "failed_items": [f"{type(exc).__name__}: {exc}"],
            "traceback": traceback.format_exc(),
            "formal_strict_names_unlocked": False,
            "strict_reproduction_ready": False,
        }
    write_json(report_path, report)
    _write_markdown(markdown_path, report)
    write_json(manifest_path, {
        "status": report["status"],
        "run_id": run_id,
        "config_path": os.path.abspath(args.config),
        "output_dir": output_dir,
        "report_path": report_path,
        "formal_strict_names_unlocked": False,
        "strict_reproduction_ready": False,
    })
    status = report["status"]
    print(f"status={status} output_dir={output_dir}")
    return 0 if status == "STREAMING_LONG_PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

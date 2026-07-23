"""Validate strict H2O SDPA side-channel scores against an independent reference."""
from __future__ import annotations

import argparse
import os
import sys
import traceback

import torch

from src.kv.h2o_prefill_core import ONLINE_TOKENWISE_LEGACY
from src.kv.strict_backend.cache_state import H2O_STRICT_CANDIDATE, QwenStrictKVCache
from src.kv.strict_backend.generation_loop import encode_chat_prompt
from src.kv.strict_backend.qwen_attention_adapter import InstalledQwenStrictAdapters
from src.kv.strict_backend.sidechannel_validation import H2OSideChannelCapture
from src.utils.io import ensure_dir, read_yaml, timestamp_id, write_json
from src.utils.seed import set_seed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run real-Qwen H2O side-channel numerical validation.")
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
    prompt = "Validate H2O side-channel scores with deterministic Qwen attention tensors."
    filler = " bounded heavy hitter cache reference token"
    while True:
        encoded = encode_chat_prompt(tokenizer, prompt, torch.device("cpu"))
        count = int(encoded["input_ids"].shape[-1])
        if count >= int(target_tokens):
            return prompt, count
        prompt += filler


def _write_markdown(path: str, report: dict) -> None:
    aggregate = report.get('aggregate') or {}
    lines = [
        "# H2O Side-Channel Numerical Validation",
        "",
        f"- Status: **{report.get('status')}**",
        f"- Stage-C eligible: `{report.get('stage_c_eligible')}`",
        f"- Prompt tokens: `{report.get('prompt_tokens')}`",
        f"- Decode steps: `{report.get('decode_steps')}`",
        "- Candidate: strict H2O SDPA side-channel collector.",
        "- Reference: independent Q/K matmul, mask, softmax, and mean GQA aggregation.",
        "",
        "## Aggregate",
        "",
        f"- max absolute score error: `{aggregate.get('max_abs_score_error')}`",
        f"- mean absolute score error: `{aggregate.get('mean_abs_score_error')}`",
        f"- minimum Pearson: `{aggregate.get('min_pearson')}`",
        f"- minimum Spearman: `{aggregate.get('min_spearman')}`",
        f"- minimum heavy top-k overlap: `{aggregate.get('min_topk_overlap')}`",
        f"- eviction-index exact-match rate: `{aggregate.get('eviction_indices_exact_match_rate')}`",
        f"- deterministic tie breaking: `{aggregate.get('tie_breaking')}`",
        "",
    ]
    failed = report.get('failed_items') or []
    lines.append("## Failures")
    lines.append("")
    if failed:
        lines.extend(f"- {item}" for item in failed)
    else:
        lines.append("- None")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = read_yaml(args.config)
    run_id = args.run_id or timestamp_id()
    output_root = cfg.get("output_root", "outputs/h2o_sidechannel_validation")
    output_dir = os.path.abspath(args.output_dir or f"{output_root}_{run_id}")
    ensure_dir(output_dir)
    report_path = os.path.join(output_dir, "h2o_sidechannel_validation.json")
    markdown_path = os.path.join(output_dir, "h2o_sidechannel_validation.md")
    manifest_path = os.path.join(output_dir, "run_manifest.json")
    report = {"status": "SIDECHANNEL_FAILED", "stage_c_eligible": False, "failed_items": []}
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        set_seed(int(cfg.get("seed", 42)))
        model_cfg = dict(cfg["model"])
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
        prompt, prompt_tokens = _build_prompt(tokenizer, int(validation["target_prompt_tokens"]))
        device = next(model.parameters()).device
        encoded = encode_chat_prompt(tokenizer, prompt, device)
        input_ids = encoded["input_ids"]
        input_mask = encoded.get("attention_mask")
        no_padding = bool(input_mask is not None and torch.all(input_mask == 1).item())
        capture = H2OSideChannelCapture(
            num_layers=int(model.config.num_hidden_layers),
            num_kv_heads=int(model.config.num_key_value_heads),
            heavy_budget=int(strict_cfg["heavy_budget"]),
            recent_budget=int(strict_cfg["recent_budget"]),
        )
        cache = QwenStrictKVCache(
            model.config,
            H2O_STRICT_CANDIDATE,
            kv_budget=int(strict_cfg["kv_budget"]),
            heavy_budget=int(strict_cfg["heavy_budget"]),
            recent_budget=int(strict_cfg["recent_budget"]),
            h2o_attention_capture=capture,
            h2o_prefill_mode=ONLINE_TOKENWISE_LEGACY,
            allow_legacy_h2o_prefill=True,
        )
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        generated = []
        logits = None
        with InstalledQwenStrictAdapters(model), torch.no_grad():
            for token_id in input_ids[0].tolist():
                logical_position = cache.tokens_seen
                rope_position = cache.begin_step(logical_position)
                token = torch.tensor([[token_id]], dtype=torch.long, device=device)
                position_ids = torch.tensor([[rope_position]], dtype=torch.long, device=device)
                output = model(input_ids=token, attention_mask=None, position_ids=position_ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
                capture.finalize_step(cache)
                logits = output.logits[:, -1, :]
            for _ in range(int(validation["decode_steps"])):
                token_id = int(torch.argmax(logits, dim=-1).item())
                generated.append(token_id)
                logical_position = cache.tokens_seen
                rope_position = cache.begin_step(logical_position)
                token = torch.tensor([[token_id]], dtype=torch.long, device=device)
                position_ids = torch.tensor([[rope_position]], dtype=torch.long, device=device)
                output = model(input_ids=token, attention_mask=None, position_ids=position_ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
                capture.finalize_step(cache)
                logits = output.logits[:, -1, :]
        cache.validate()
        report = capture.report(atol=float(validation["atol"]), min_rank_overlap=float(validation["min_rank_overlap"]))
        failed = []
        if bool(validation.get("require_boundary_eviction", True)) and int(report["aggregate"]["boundary_step_count"]) < 1:
            failed.append("no boundary eviction step was captured")
        if bool(validation.get("require_no_padding_case", True)) and not no_padding:
            failed.append("real Qwen validation input unexpectedly contains padding")
        if bool(validation.get("require_causal_mask_case", True)) and not report["mask_checks"]:
            failed.append("causal-mask reference case was not evaluated")
        if bool(validation.get("require_invalid_mask_case", True)) and not all(item["invalid_scores_zero"] for item in report["mask_checks"]):
            failed.append("invalid-mask scores were not exactly zero")
        report["failed_items"] = failed
        if failed:
            report["status"] = "SIDECHANNEL_FAILED"
            report["stage_c_eligible"] = False
        peak_allocated = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else None
        peak_reserved = torch.cuda.max_memory_reserved() / (1024 * 1024) if torch.cuda.is_available() else None
        report.update({
            "run_id": run_id,
            "output_dir": output_dir,
            "prompt": prompt,
            "prompt_tokens": prompt_tokens,
            "decode_steps": int(validation["decode_steps"]),
            "generated_token_ids": generated,
            "no_padding_input": no_padding,
            "attention_mask_mode": "implicit_tokenwise_causal_for_production_plus_explicit_causal_and_invalid_mask_reference_cases",
            "model": {
                "path": model_cfg["path"],
                "attention_backend": backend_name,
                "num_layers": int(model.config.num_hidden_layers),
                "num_attention_heads": int(model.config.num_attention_heads),
                "num_key_value_heads": int(model.config.num_key_value_heads),
                "query_heads_per_kv_head": int(model.config.num_attention_heads // model.config.num_key_value_heads),
            },
            "strict_config": strict_cfg,
            "prefill_mode": ONLINE_TOKENWISE_LEGACY,
            "result_scope": "decode-sidechannel legacy-prefill regression only",
            "peak_cuda_allocated_mb": peak_allocated,
            "peak_cuda_reserved_mb": peak_reserved,
            "formal_strict_names_unlocked": False,
            "strict_reproduction_ready": False,
        })
    except Exception as exc:
        report = {
            "status": "SIDECHANNEL_FAILED",
            "stage_c_eligible": False,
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
    return 0 if status in {"SCORE_ALLCLOSE", "EVICTION_EQUIVALENT"} else 1


if __name__ == "__main__":
    raise SystemExit(main())

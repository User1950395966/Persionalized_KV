"""Original-SDPA versus tokenwise strict-backend calibration utilities."""
from __future__ import annotations

import time
from typing import List, Optional

import torch
from transformers.cache_utils import DynamicCache

from src.kv.strict_backend.generation_loop import (
    StrictGenerationResult,
    encode_chat_prompt,
    topk_logits,
)
from src.kv.strict_backend.qwen_attention_adapter import QwenStrictAttentionAdapter


CALIBRATION_LEVELS = (
    "LOGIT_ALLCLOSE",
    "TOKEN_EXACT",
    "TASK_SCORE_ONLY",
    "FAILED",
)


def _peak_memory() -> tuple[Optional[float], Optional[float]]:
    if not torch.cuda.is_available():
        return None, None
    return (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2),
        round(torch.cuda.max_memory_reserved() / (1024 * 1024), 2),
    )


def generate_original_sdpa(
    model,
    tokenizer,
    prompt: str,
    *,
    max_new_tokens: int,
    top_k: int = 5,
) -> StrictGenerationResult:
    """Run the original one-shot Qwen SDPA prefill plus greedy decode."""
    if any(isinstance(layer.self_attn, QwenStrictAttentionAdapter) for layer in model.model.layers):
        raise RuntimeError("original SDPA calibration requires restored Qwen attention modules")
    if str(getattr(model.config, "_attn_implementation", "")).lower() != "sdpa":
        raise RuntimeError("original calibration requires SDPA")
    device = next(model.parameters()).device
    encoded = encode_chat_prompt(tokenizer, prompt, device)
    input_ids = encoded["input_ids"]
    tokenizer_mask_shape = list(encoded["attention_mask"].shape) if encoded["attention_mask"] is not None else None
    cache = DynamicCache(config=model.config)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    generated: List[int] = []
    step_logits: List[torch.Tensor] = []
    steps = []
    with torch.no_grad():
        output = model(
            input_ids=input_ids,
            attention_mask=None,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        logits = output.logits[:, -1, :]
        for step in range(int(max_new_tokens)):
            logits_cpu = logits.detach().float().cpu()
            step_logits.append(logits_cpu)
            next_token = int(torch.argmax(logits, dim=-1).item())
            generated.append(next_token)
            steps.append({
                "step": step,
                "input_token_id": int(input_ids[0, -1].item()) if step == 0 else generated[-2],
                "selected_token_id": next_token,
                "top_k_logits": topk_logits(logits_cpu, top_k),
                "cache_length": int(cache.get_seq_length()),
                "cache_logical_tokens_seen": int(input_ids.shape[1]) + step,
                "cache_rope_position": int(input_ids.shape[1]) - 1 + step,
                "attention_mask_shape": None,
            })
            if next_token == tokenizer.eos_token_id or step + 1 >= int(max_new_tokens):
                break
            token = torch.tensor([[next_token]], dtype=torch.long, device=device)
            output = model(
                input_ids=token,
                attention_mask=None,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            logits = output.logits[:, -1, :]

    latency = time.time() - start
    allocated_mb, reserved_mb = _peak_memory()
    first_layer = cache.layers[0]
    cache_shape = list(first_layer.keys.shape) if first_layer.is_initialized else None
    return StrictGenerationResult(
        policy="original_sdpa_full_kv",
        prompt=prompt,
        rendered_prompt=encoded["rendered_prompt"],
        prompt_token_ids=input_ids[0].tolist(),
        generated_token_ids=generated,
        decoded_text=tokenizer.decode(generated, skip_special_tokens=True).strip(),
        step_logits=step_logits,
        generation_steps=steps,
        cache_snapshot={
            "policy": "original_sdpa_full_kv",
            "tokens_seen": int(input_ids.shape[1]) + max(0, len(generated) - 1),
            "retained_length": int(cache.get_seq_length()),
            "first_layer_key_shape": cache_shape,
            "attention_backend": "sdpa",
        },
        policy_checks={"full_kv": True},
        runtime_stats={
            "latency_seconds": round(latency, 6),
            "tokens_per_second": round(len(generated) / latency, 6) if latency > 0 else None,
            "peak_cuda_allocated_mb": allocated_mb,
            "peak_cuda_reserved_mb": reserved_mb,
            "prompt_tokens": int(input_ids.shape[1]),
            "generated_tokens": len(generated),
            "tokenizer_attention_mask_shape": tokenizer_mask_shape,
            "model_attention_backend": "sdpa",
            "prefill_mode": "one_shot",
        },
    )


def _token_exact_match_rate(left: List[int], right: List[int]) -> float:
    denominator = max(len(left), len(right))
    if denominator == 0:
        return 1.0
    matches = sum(a == b for a, b in zip(left, right))
    return matches / denominator


def _first_divergence(left: List[int], right: List[int]) -> Optional[int]:
    for index in range(max(len(left), len(right))):
        if index >= len(left) or index >= len(right) or left[index] != right[index]:
            return index
    return None


def compare_generation_results(
    original: StrictGenerationResult,
    strict_full: StrictGenerationResult,
    *,
    atol: float,
    rtol: float,
) -> dict:
    if original.prompt_token_ids != strict_full.prompt_token_ids:
        raise RuntimeError("calibration prompt token IDs differ")
    comparable_steps = min(len(original.step_logits), len(strict_full.step_logits))
    if comparable_steps < 1:
        raise RuntimeError("calibration has no comparable logit steps")

    max_errors = []
    mean_errors = []
    allclose_steps = []
    for step in range(comparable_steps):
        left = original.step_logits[step]
        right = strict_full.step_logits[step]
        if tuple(left.shape) != tuple(right.shape):
            raise RuntimeError(f"calibration logit shape differs at step {step}")
        difference = (left - right).abs()
        max_errors.append(float(difference.max().item()))
        mean_errors.append(float(difference.mean().item()))
        allclose_steps.append(bool(torch.allclose(left, right, atol=float(atol), rtol=float(rtol))))

    tokens_exact = original.generated_token_ids == strict_full.generated_token_ids
    final_text_exact = original.decoded_text == strict_full.decoded_text
    all_logits_close = (
        len(original.step_logits) == len(strict_full.step_logits)
        and all(allclose_steps)
    )
    if all_logits_close and tokens_exact:
        level = "LOGIT_ALLCLOSE"
    elif tokens_exact:
        level = "TOKEN_EXACT"
    elif final_text_exact:
        level = "TASK_SCORE_ONLY"
    else:
        level = "FAILED"

    first_difference = (original.step_logits[0] - strict_full.step_logits[0]).abs()
    return {
        "calibration_level": level,
        "logit_allclose": all_logits_close,
        "atol": float(atol),
        "rtol": float(rtol),
        "max_absolute_logit_error": max(max_errors),
        "mean_absolute_logit_error": sum(mean_errors) / len(mean_errors),
        "first_step_max_absolute_logit_error": float(first_difference.max().item()),
        "first_step_mean_absolute_logit_error": float(first_difference.mean().item()),
        "first_step_top1_token_match": (
            original.generation_steps[0]["selected_token_id"]
            == strict_full.generation_steps[0]["selected_token_id"]
        ),
        "generated_token_exact_match_rate": _token_exact_match_rate(
            original.generated_token_ids,
            strict_full.generated_token_ids,
        ),
        "generated_tokens_exact": tokens_exact,
        "final_text_exact_match": final_text_exact,
        "first_divergence_step": _first_divergence(
            original.generated_token_ids,
            strict_full.generated_token_ids,
        ),
        "comparable_logit_steps": comparable_steps,
        "original": original.to_report_dict(),
        "strict_full": strict_full.to_report_dict(),
    }


def validate_calibration_report_schema(report: dict) -> None:
    required = {
        "calibration_level",
        "max_absolute_logit_error",
        "mean_absolute_logit_error",
        "first_step_top1_token_match",
        "generated_token_exact_match_rate",
        "final_text_exact_match",
        "first_divergence_step",
        "original",
        "strict_full",
    }
    missing = sorted(required - set(report))
    if missing:
        raise ValueError(f"calibration report is missing fields: {missing}")
    if report["calibration_level"] not in CALIBRATION_LEVELS:
        raise ValueError(f"invalid calibration level: {report['calibration_level']}")

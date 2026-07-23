"""Shared tokenwise generation loop for Qwen strict-KV policies."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch

from src.kv.strict_backend.cache_state import (
    FULL_KV_STRICT_BACKEND,
    H2O_STRICT_CANDIDATE,
    STREAMINGLLM_STRICT_CANDIDATE,
    QwenStrictKVCache,
)
from src.kv.h2o_prefill_core import ONLINE_TOKENWISE_LEGACY, PAPER_STYLE_FULL_PROMPT
from src.kv.strict_backend.qwen_attention_adapter import InstalledQwenStrictAdapters


def encode_chat_prompt(tokenizer, prompt: str, device: torch.device) -> dict:
    try:
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        rendered = prompt
    encoded = tokenizer(rendered, return_tensors="pt", truncation=False)
    return {
        "rendered_prompt": rendered,
        "input_ids": encoded["input_ids"].to(device),
        "attention_mask": encoded.get("attention_mask").to(device) if encoded.get("attention_mask") is not None else None,
    }


def topk_logits(logits: torch.Tensor, k: int) -> List[dict]:
    k = min(int(k), int(logits.shape[-1]))
    values, indices = torch.topk(logits.float(), k=k, dim=-1)
    return [
        {"token_id": int(token_id), "logit": float(value)}
        for token_id, value in zip(indices[0].tolist(), values[0].tolist())
    ]


@dataclass
class StrictGenerationResult:
    policy: str
    prompt: str
    rendered_prompt: str
    prompt_token_ids: List[int]
    generated_token_ids: List[int]
    decoded_text: str
    step_logits: List[torch.Tensor] = field(repr=False)
    generation_steps: List[dict] = field(default_factory=list)
    cache_snapshot: Dict[str, object] = field(default_factory=dict)
    policy_checks: Dict[str, object] = field(default_factory=dict)
    runtime_stats: Dict[str, object] = field(default_factory=dict)

    def to_report_dict(self) -> dict:
        return {
            "policy": self.policy,
            "prompt": self.prompt,
            "rendered_prompt": self.rendered_prompt,
            "prompt_token_ids": self.prompt_token_ids,
            "generated_token_ids": self.generated_token_ids,
            "decoded_text": self.decoded_text,
            "generation_steps": self.generation_steps,
            "cache_snapshot": self.cache_snapshot,
            "policy_checks": self.policy_checks,
            "runtime_stats": self.runtime_stats,
        }


class StrictQwenGenerationBackend:
    """Run all strict policies with one deterministic tokenwise loop."""

    def __init__(self, model, tokenizer, *, max_new_tokens: int = 8, top_k: int = 5, stop_on_eos: bool = True):
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = int(max_new_tokens)
        self.top_k = int(top_k)
        self.stop_on_eos = bool(stop_on_eos)
        if self.max_new_tokens < 1:
            raise ValueError("strict generation requires max_new_tokens >= 1")
        if str(getattr(model.config, "_attn_implementation", "")).lower() != "sdpa":
            raise RuntimeError("strict Qwen backend currently requires the SDPA model backend")
        if int(model.config.num_attention_heads) % int(model.config.num_key_value_heads):
            raise RuntimeError("Qwen query heads must divide evenly across KV heads")

    @property
    def model_device(self) -> torch.device:
        return next(self.model.parameters()).device

    @staticmethod
    def _peak_memory() -> tuple[Optional[float], Optional[float]]:
        if not torch.cuda.is_available():
            return None, None
        allocated = torch.cuda.max_memory_allocated() / (1024 * 1024)
        reserved = torch.cuda.max_memory_reserved() / (1024 * 1024)
        return round(allocated, 2), round(reserved, 2)

    @staticmethod
    def _synchronize(device: torch.device) -> None:
        if torch.cuda.is_available() and device.type == "cuda":
            torch.cuda.synchronize(device)

    def _policy_checks(self, cache: QwenStrictKVCache, prompt_length: int) -> dict:
        snapshot = cache.snapshot()
        diagnostic = snapshot.get("diagnostic") or {}
        diagnostic_mode = diagnostic.get("mode")
        effective_limit = diagnostic.get("effective_cache_limit", cache.kv_budget)
        checks = {
            "cache_length_within_budget": (
                cache.policy == FULL_KV_STRICT_BACKEND
                or snapshot["retained_length"] <= int(effective_limit)
            ),
            "eviction_count": snapshot["eviction_count"],
            "diagnostic_only": diagnostic_mode is not None,
            "diagnostic_mode": diagnostic_mode,
            "effective_cache_limit": effective_limit,
        }
        if cache.policy == STREAMINGLLM_STRICT_CANDIDATE:
            checks.update({
                "sink_retention_rate": snapshot["sink_retention_rate"],
                "recent_retention_rate": snapshot["recent_retention_rate"],
                "position_plan_valid": True,
                "compression_triggered": prompt_length > cache.kv_budget or snapshot["eviction_count"] > 0,
            })
        if cache.policy == H2O_STRICT_CANDIDATE:
            summaries = [
                layer_summary
                for step in snapshot["score_summary_history"]
                for layer_summary in step["layers"]
            ]
            nontrivial = [row for row in summaries if int(row["key_length"]) > 1]
            positions = snapshot["logical_positions"]
            layouts = {
                tuple(positions[layer][head])
                for layer in range(len(positions))
                for head in range(len(positions[layer]))
            }
            layer_layouts = {
                tuple(tuple(head_positions) for head_positions in layer_positions)
                for layer_positions in positions
            }
            per_head_difference = any(
                len({tuple(head_positions) for head_positions in layer_positions}) > 1
                for layer_positions in positions
            )
            heavy_budget = cache.h2o_policy.heavy_budget
            earliest_tie = tuple(range(heavy_budget))
            heavy_layouts = {
                tuple(positions[layer][head][:heavy_budget])
                for layer in range(len(positions))
                for head in range(len(positions[layer]))
            }
            prefill = snapshot.get("h2o_prefill") or {}
            checks.update({
                "attention_score_nonempty": bool(summaries),
                "attention_score_finite": bool(summaries),
                "attention_score_nonzero": bool(summaries) and all(row["nonzero_rate"] > 0 for row in summaries),
                "attention_score_has_variance": bool(nontrivial) and any(row["score_std"] > 0 for row in nontrivial),
                "heavy_selection_not_zero_tie": heavy_layouts != {earliest_tie},
                "per_layer_selection_difference": len(layer_layouts) > 1,
                "per_kv_head_selection_difference": per_head_difference,
                "layer_head_layout_count": len(layouts),
                "gqa_aggregation": "mean_softmax_probabilities_within_each_query_head_group",
                "h2o_prefill_mode": prefill.get("mode"),
                "h2o_prefill_complete": bool(prefill.get("complete")),
                "h2o_prefill_query_count": int(prefill.get("query_rows_accumulated", 0)),
                "h2o_initial_selection_count": int(prefill.get("initial_selection_count", 0)),
                "h2o_prefill_fallback_used": bool(prefill.get("fallback_used")),
                "paper_style_prefill_valid": (
                    prefill.get("mode") == PAPER_STYLE_FULL_PROMPT
                    and bool(prefill.get("complete"))
                    and int(prefill.get("query_rows_accumulated", 0)) == int(prompt_length)
                    and int(prefill.get("initial_selection_count", 0)) == 1
                    and not bool(prefill.get("fallback_used"))
                ),
                "compression_triggered": prompt_length > cache.kv_budget or snapshot["eviction_count"] > 0,
            })
        return checks

    def generate(
        self,
        prompt: str,
        policy: str,
        *,
        kv_budget: int,
        sink_size: int = 4,
        heavy_budget: int | None = None,
        recent_budget: int | None = None,
        h2o_prefill_mode: str = PAPER_STYLE_FULL_PROMPT,
        allow_legacy_h2o_prefill: bool = False,
        diagnostic_mode: str | None = None,
        protected_positions: Optional[List[int]] = None,
        history_budget: int | None = None,
        record_retained_positions: bool = False,
        result_policy_name: str | None = None,
        expected_prompt_token_ids: Optional[List[int]] = None,
    ) -> StrictGenerationResult:
        tokenization_started = time.perf_counter()
        encoded = encode_chat_prompt(self.tokenizer, prompt, self.model_device)
        tokenization_seconds = time.perf_counter() - tokenization_started
        input_ids = encoded["input_ids"]
        if int(input_ids.shape[0]) != 1 or int(input_ids.shape[1]) < 1:
            raise RuntimeError("strict backend requires one non-empty prompt")
        tokenizer_mask_shape = list(encoded["attention_mask"].shape) if encoded["attention_mask"] is not None else None
        actual_prompt_ids = [int(value) for value in input_ids[0].tolist()]
        if expected_prompt_token_ids is not None and actual_prompt_ids != list(map(int, expected_prompt_token_ids)):
            raise RuntimeError("diagnostic generation token IDs differ from the frozen prompt")
        prompt_length = int(input_ids.shape[1])
        if policy == H2O_STRICT_CANDIDATE and h2o_prefill_mode == ONLINE_TOKENWISE_LEGACY:
            if not allow_legacy_h2o_prefill:
                raise RuntimeError("legacy H2O prefill requires explicit opt-in")
            if result_policy_name != "h2o_online_prefill_legacy_candidate":
                raise RuntimeError("legacy H2O prefill must use its explicit legacy result name")
        cache = QwenStrictKVCache(
            self.model.config,
            policy,
            kv_budget=kv_budget,
            sink_size=sink_size,
            heavy_budget=heavy_budget,
            recent_budget=recent_budget,
            h2o_prefill_mode=h2o_prefill_mode if policy == H2O_STRICT_CANDIDATE else None,
            allow_legacy_h2o_prefill=allow_legacy_h2o_prefill,
            diagnostic_mode=diagnostic_mode,
            prompt_length=prompt_length,
            protected_positions=protected_positions,
            history_budget=history_budget,
            record_retained_positions=record_retained_positions,
        )

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        step_logits: List[torch.Tensor] = []
        generation_steps: List[dict] = []
        generated: List[int] = []

        with InstalledQwenStrictAdapters(self.model), torch.no_grad():
            logits = None
            self._synchronize(self.model_device)
            prefill_started = time.perf_counter()
            for logical_position, token_id in enumerate(input_ids[0].tolist()):
                rope_position = cache.begin_step(logical_position)
                token = torch.tensor([[token_id]], dtype=torch.long, device=self.model_device)
                position_ids = torch.tensor([[rope_position]], dtype=torch.long, device=self.model_device)
                output = self.model(
                    input_ids=token,
                    attention_mask=None,
                    position_ids=position_ids,
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                logits = output.logits[:, -1, :]

            self._synchronize(self.model_device)
            prefill_seconds = time.perf_counter() - prefill_started
            self._synchronize(self.model_device)
            decode_started = time.perf_counter()
            for generation_step in range(self.max_new_tokens):
                logits_cpu = logits.detach().float().cpu()
                step_logits.append(logits_cpu)
                next_token = int(torch.argmax(logits, dim=-1).item())
                generated.append(next_token)
                step_allocated_mb, step_reserved_mb = self._peak_memory()
                generation_steps.append({
                    "step": generation_step,
                    "input_token_id": int(input_ids[0, -1].item()) if generation_step == 0 else generated[-2],
                    "selected_token_id": next_token,
                    "top_k_logits": topk_logits(logits_cpu, self.top_k),
                    "cache_length": cache.get_seq_length(0),
                    "cache_logical_tokens_seen": cache.tokens_seen,
                    "cache_rope_position": cache.position_trace[-1]["rope_position"],
                    "attention_mask_shape": None,
                    "peak_cuda_allocated_mb": step_allocated_mb,
                    "peak_cuda_reserved_mb": step_reserved_mb,
                })
                if (self.stop_on_eos and next_token == self.tokenizer.eos_token_id) or generation_step + 1 >= self.max_new_tokens:
                    break
                logical_position = cache.tokens_seen
                rope_position = cache.begin_step(logical_position)
                token = torch.tensor([[next_token]], dtype=torch.long, device=self.model_device)
                position_ids = torch.tensor([[rope_position]], dtype=torch.long, device=self.model_device)
                output = self.model(
                    input_ids=token,
                    attention_mask=None,
                    position_ids=position_ids,
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                logits = output.logits[:, -1, :]

        self._synchronize(self.model_device)
        decode_seconds = time.perf_counter() - decode_started
        latency = time.perf_counter() - start
        allocated_mb, reserved_mb = self._peak_memory()
        cache.validate()
        decoded = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        runtime_stats = {
            "latency_seconds": round(latency, 6),
            "tokens_per_second": round(len(generated) / latency, 6) if latency > 0 else None,
            "peak_cuda_allocated_mb": allocated_mb,
            "peak_cuda_reserved_mb": reserved_mb,
            "prompt_tokens": int(input_ids.shape[1]),
            "generated_tokens": len(generated),
            "tokenizer_attention_mask_shape": tokenizer_mask_shape,
            "model_attention_backend": str(self.model.config._attn_implementation),
            "stop_on_eos": self.stop_on_eos,
            "diagnostic_mode": diagnostic_mode,
            "result_policy_name": result_policy_name or policy,
            "protected_position_count": len(protected_positions or []),
            "history_budget": history_budget,
            "h2o_prefill_mode": cache.h2o_prefill_mode,
            "h2o_legacy_prefill_opt_in": cache.allow_legacy_h2o_prefill,
            "timing": {
                "tokenization_seconds": round(tokenization_seconds, 6),
                "prefill_seconds": round(prefill_seconds, 6),
                "prefill_score_seconds": round(prefill_seconds, 6) if policy == H2O_STRICT_CANDIDATE else None,
                "initial_cache_selection_seconds": round(float((cache.snapshot().get("h2o_prefill") or {}).get("timing", {}).get("initial_cache_selection_seconds", 0.0)), 6) if policy == H2O_STRICT_CANDIDATE else None,
                "decode_selection_cpu_seconds": round(float((cache.snapshot().get("h2o_prefill") or {}).get("timing", {}).get("decode_selection_cpu_seconds", 0.0)), 6) if policy == H2O_STRICT_CANDIDATE else None,
                "decode_seconds": round(decode_seconds, 6),
            },
        }
        return StrictGenerationResult(
            policy=result_policy_name or policy,
            prompt=prompt,
            rendered_prompt=encoded["rendered_prompt"],
            prompt_token_ids=actual_prompt_ids,
            generated_token_ids=generated,
            decoded_text=decoded,
            step_logits=step_logits,
            generation_steps=generation_steps,
            cache_snapshot=cache.snapshot(),
            policy_checks=self._policy_checks(cache, int(input_ids.shape[1])),
            runtime_stats=runtime_stats,
        )

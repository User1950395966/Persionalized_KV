"""HuggingFace causal LM wrapper with custom KV-cache policy decoding."""
from __future__ import annotations

import time
from typing import Dict, Optional, Tuple

import torch

from src.kv.base_cache import KVCachePolicy


def _profile_token_count(prompt: str, tokenizer) -> int:
    start = prompt.find("[User History]")
    if start < 0:
        return 0
    start += len("[User History]")
    end = prompt.find("[Current Input]", start)
    profile_text = prompt[start:end if end >= 0 else len(prompt)].strip()
    if not profile_text or profile_text == "(no profile provided)":
        return 0
    return int(len(tokenizer(profile_text, add_special_tokens=False).get("input_ids", [])))


class HFLMWrapper:
    def __init__(self, cfg: dict):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = cfg.get("path") or cfg.get("model_path")
        if not path:
            raise ValueError("model.path is required")
        dtype_name = str(cfg.get("dtype", "bfloat16")).lower()
        dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float16 if dtype_name in {"float16", "fp16"} else torch.float32
        self.device = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        device_map = cfg.get("device_map", None)
        if device_map is None and self.device == "cuda":
            device_map = "auto"
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        load_kwargs = {
            "torch_dtype": dtype,
            "device_map": device_map,
            "local_files_only": True,
            "trust_remote_code": True,
        }
        attn_impl = cfg.get("attn_implementation", "eager")
        if attn_impl:
            load_kwargs["attn_implementation"] = attn_impl
        try:
            self.model = AutoModelForCausalLM.from_pretrained(path, **load_kwargs)
        except TypeError:
            load_kwargs.pop("attn_implementation", None)
            self.model = AutoModelForCausalLM.from_pretrained(path, **load_kwargs)
        self.model.eval()
        self.configured_attn_implementation = str(attn_impl or "")
        self.attn_backend = str(
            getattr(self.model.config, "_attn_implementation", self.configured_attn_implementation)
            or self.configured_attn_implementation
        ).lower()
        self.expected_num_layers = getattr(self.model.config, "num_hidden_layers", None)
        if device_map is None:
            self.model.to(self.device)
        self.max_new_tokens = int(cfg.get("max_new_tokens", 16))
        self.temperature = float(cfg.get("temperature", 0.0))
        self.top_p = float(cfg.get("top_p", 1.0))
        self.do_sample = bool(cfg.get("do_sample", False))

    @property
    def model_device(self):
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device(self.device)

    def _encode_prompt(self, prompt: str):
        try:
            text = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
        except Exception:
            text = prompt
        return self.tokenizer(text, return_tensors="pt", truncation=False).to(self.model_device)

    def count_prompt_tokens(self, prompt: str) -> int:
        return int(self._encode_prompt(prompt)["input_ids"].shape[-1])

    def profile_token_count(self, prompt: str) -> int:
        return _profile_token_count(prompt, self.tokenizer)

    def _validate_attention_backend(self, policy: KVCachePolicy) -> None:
        actual_backend = str(
            getattr(self.model.config, "_attn_implementation", self.attn_backend) or self.attn_backend
        ).lower()
        self.attn_backend = actual_backend
        if actual_backend != "eager":
            raise RuntimeError(
                f"{getattr(policy, 'method', 'policy')} requires eager attention, got {actual_backend!r}"
            )
        setter = getattr(policy, "set_attention_backend", None)
        if callable(setter):
            setter(actual_backend)

    @staticmethod
    def _require_attention_output(attentions, phase: str) -> None:
        if attentions is None:
            raise RuntimeError(f"{phase}: output_attentions=True returned None")
        try:
            layers = list(attentions)
        except TypeError as exc:
            raise RuntimeError(f"{phase}: attention output is not iterable") from exc
        if not layers or not any(layer is not None for layer in layers):
            raise RuntimeError(f"{phase}: output_attentions=True returned no usable layers")

    def _sample_next(self, logits: torch.Tensor) -> torch.Tensor:
        logits = logits[:, -1, :]
        if not self.do_sample or self.temperature <= 0:
            return torch.argmax(logits, dim=-1, keepdim=True)
        logits = logits / max(1e-6, self.temperature)
        probs = torch.softmax(logits, dim=-1)
        if self.top_p < 1.0:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cum = torch.cumsum(sorted_probs, dim=-1)
            mask = cum > self.top_p
            mask[..., 1:] = mask[..., :-1].clone()
            mask[..., 0] = False
            sorted_probs = sorted_probs.masked_fill(mask, 0.0)
            sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
            next_sorted = torch.multinomial(sorted_probs, num_samples=1)
            return sorted_idx.gather(-1, next_sorted)
        return torch.multinomial(probs, num_samples=1)

    @staticmethod
    def _peak_memory_mb() -> Optional[float]:
        if not torch.cuda.is_available():
            return None
        return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

    def generate_with_policy(self, prompt: str, policy: KVCachePolicy) -> Tuple[str, Dict[str, object]]:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        policy.expected_num_layers = self.expected_num_layers
        policy.reset()
        need_attentions = bool(getattr(policy, "requires_attentions", False))
        if need_attentions:
            self._validate_attention_backend(policy)
        enc = self._encode_prompt(prompt)
        input_ids = enc["input_ids"]
        attention_mask = enc.get("attention_mask")
        original_prompt_kv_len = int(input_ids.shape[-1])
        profile_tokens = _profile_token_count(prompt, self.tokenizer)
        t0 = time.time()
        past = None
        generated = []
        need_attentions = bool(getattr(policy, "requires_attentions", False))
        with torch.no_grad():
            out = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=True,
                output_attentions=need_attentions,
                return_dict=True,
            )
            past = policy.compress_prefill(out.past_key_values, attentions=out.attentions, input_ids=input_ids)
            next_token = self._sample_next(out.logits)
            generated = [int(next_token.item())]

            for step in range(1, self.max_new_tokens):
                if generated[-1] == self.tokenizer.eos_token_id:
                    break
                dec_out = self.model(
                    input_ids=next_token,
                    past_key_values=past,
                    use_cache=True,
                    output_attentions=need_attentions,
                    return_dict=True,
                )
                past = policy.update_decode(dec_out.past_key_values, attentions=dec_out.attentions, input_ids=next_token, step=step)
                next_token = self._sample_next(dec_out.logits)
                generated.append(int(next_token.item()))

        latency = time.time() - t0
        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        stats = policy.stats()
        final_cache_len = policy.retained_kv_len
        retained_prompt_kv_len = min(final_cache_len, original_prompt_kv_len)
        stats.update({
            "original_seq_len": original_prompt_kv_len,
            "original_prompt_kv_len": original_prompt_kv_len,
            "retained_kv_len": final_cache_len,
            "retained_prompt_kv_len": retained_prompt_kv_len,
            "final_cache_len": final_cache_len,
            "profile_tokens": profile_tokens,
            "compression_ratio": retained_prompt_kv_len / original_prompt_kv_len if original_prompt_kv_len else 1.0,
            "latency": round(latency, 4),
            "peak_memory": self._peak_memory_mb(),
            "tokens_per_second": round(len(generated) / latency, 4) if latency > 0 else None,
            "generated_tokens": len(generated),
        })
        return text, stats

"""Qwen2 attention adapter for the isolated strict-KV backend."""
from __future__ import annotations

from contextlib import AbstractContextManager
from typing import List

import torch
from torch import nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen2.modeling_qwen2 import (
    apply_rotary_pos_emb,
    eager_attention_forward,
    rotate_half,
)

from src.kv.strict_backend.cache_state import H2O_STRICT_CANDIDATE, QwenStrictKVCache
from src.kv.strict_backend.score_collector import collect_current_query_scores


def apply_rope_to_cached_keys(
    pre_rope_key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    if pre_rope_key.dim() != 4 or cos.dim() != 3 or sin.dim() != 3:
        raise ValueError("cached key RoPE tensors have invalid ranks")
    if int(pre_rope_key.shape[-2]) != int(cos.shape[-2]) or tuple(cos.shape) != tuple(sin.shape):
        raise ValueError("cached key and RoPE position lengths differ")
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (pre_rope_key * cos) + (rotate_half(pre_rope_key) * sin)


class QwenStrictAttentionAdapter(nn.Module):
    """Mirror Qwen2Attention.forward while delegating cache state to this project."""

    def __init__(self, base_attention: nn.Module, rotary_embedding: nn.Module):
        super().__init__()
        self.base_attention = base_attention
        self.rotary_embedding = rotary_embedding
        self.config = base_attention.config
        self.layer_idx = int(base_attention.layer_idx)
        self.head_dim = int(base_attention.head_dim)
        self.num_key_value_groups = int(base_attention.num_key_value_groups)
        self.scaling = float(base_attention.scaling)
        self.attention_dropout = float(base_attention.attention_dropout)
        self.is_causal = True
        self.sliding_window = base_attention.sliding_window

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values=None,
        **kwargs,
    ) -> tuple[torch.Tensor, None]:
        if not isinstance(past_key_values, QwenStrictKVCache):
            raise RuntimeError("QwenStrictAttentionAdapter requires QwenStrictKVCache")
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.base_attention.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        pre_rope_key = self.base_attention.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.base_attention.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, current_rotated_key = apply_rotary_pos_emb(query_states, pre_rope_key, cos, sin)
        view = past_key_values.append_layer(
            self.layer_idx,
            pre_rope_key=pre_rope_key,
            rotated_key=current_rotated_key,
            value=value_states,
        )
        if view.key_is_pre_rope:
            cached_cos, cached_sin = self.rotary_embedding(view.key_states, view.rope_position_ids)
            key_states = apply_rope_to_cached_keys(view.key_states, cached_cos, cached_sin)
        else:
            key_states = view.key_states

        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation,
            eager_attention_forward,
        )
        attn_output, _ = attention_interface(
            self,
            query_states,
            key_states,
            view.value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )

        if past_key_values.policy == H2O_STRICT_CANDIDATE:
            scores, score_summary = collect_current_query_scores(
                query_states,
                key_states,
                scaling=self.scaling,
                attention_mask=attention_mask,
                reduction="mean",
            )
            past_key_values.capture_h2o_attention(
                layer_idx=self.layer_idx,
                query_states=query_states,
                key_states=key_states,
                attention_mask=attention_mask,
                scaling=self.scaling,
                scores=scores,
            )
            past_key_values.record_h2o_scores(self.layer_idx, scores, score_summary.to_dict())
        else:
            past_key_values.complete_layer(self.layer_idx)

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.base_attention.o_proj(attn_output)
        return attn_output, None


class InstalledQwenStrictAdapters(AbstractContextManager):
    """Temporarily install strict adapters and restore original Qwen attention."""

    def __init__(self, model):
        if not hasattr(model, "model") or not hasattr(model.model, "layers"):
            raise TypeError("strict backend expects Qwen2ForCausalLM-compatible model structure")
        self.model = model
        self.original_attentions: List[nn.Module] = []
        self.installed = False

    def install(self):
        if self.installed:
            raise RuntimeError("Qwen strict attention adapters are already installed")
        self.original_attentions = []
        for layer in self.model.model.layers:
            original = layer.self_attn
            if isinstance(original, QwenStrictAttentionAdapter):
                raise RuntimeError("model already contains a QwenStrictAttentionAdapter")
            self.original_attentions.append(original)
            layer.self_attn = QwenStrictAttentionAdapter(original, self.model.model.rotary_emb)
        self.installed = True
        return self

    def restore(self):
        if not self.installed:
            return
        if len(self.original_attentions) != len(self.model.model.layers):
            raise RuntimeError("cannot restore Qwen attention: layer count changed")
        for layer, original in zip(self.model.model.layers, self.original_attentions):
            layer.self_attn = original
        self.original_attentions = []
        self.installed = False

    def __enter__(self):
        return self.install()

    def __exit__(self, exc_type, exc_value, traceback):
        self.restore()
        return False

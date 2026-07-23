"""Memory-safe H2O prompt score accumulation for Qwen GQA."""
from __future__ import annotations

import torch

from src.kv.h2o_prefill_core import (
    H2O_PREFILL_MODES,
    ONLINE_TOKENWISE_LEGACY,
    PAPER_STYLE_FULL_PROMPT,
    accumulate_prefill_query_row,
)
from src.kv.strict_backend.score_collector import aggregate_query_head_probabilities


def _chunk_mask(
    logits: torch.Tensor,
    *,
    query_start: int,
    attention_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    query_length = int(logits.shape[-2])
    key_length = int(logits.shape[-1])
    query_positions = torch.arange(query_start, query_start + query_length, device=logits.device)
    key_positions = torch.arange(key_length, device=logits.device)
    allowed = key_positions.view(1, 1, 1, -1) <= query_positions.view(1, 1, -1, 1)
    allowed = allowed.expand(int(logits.shape[0]), 1, -1, -1)
    additive = None
    if attention_mask is not None:
        mask = attention_mask.to(device=logits.device)
        if mask.dim() == 2:
            if tuple(mask.shape) != (int(logits.shape[0]), key_length):
                raise ValueError("2D prefill mask must be [batch, sequence]")
            valid = mask.to(dtype=torch.bool)
            allowed = allowed & valid[:, None, None, :]
            allowed = allowed & valid[:, None, query_start : query_start + query_length, None]
        elif mask.dim() == 4:
            sliced = mask[..., query_start : query_start + query_length, :key_length]
            if sliced.dtype == torch.bool:
                allowed = allowed & sliced
            else:
                additive = sliced.to(dtype=logits.dtype)
                allowed = allowed & torch.isfinite(additive) & (additive > torch.finfo(additive.dtype).min / 2)
        else:
            raise ValueError("prefill attention mask must be rank 2 or 4")
    masked = logits + additive if additive is not None else logits
    masked = masked.masked_fill(~allowed, float("-inf"))
    valid_rows = allowed.any(dim=-1, keepdim=True)
    masked = torch.where(valid_rows, masked, torch.zeros_like(masked))
    return masked, valid_rows


def chunked_prefill_attention_scores(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    scaling: float,
    attention_mask: torch.Tensor | None,
    query_chunk_size: int,
    reduction: str = "mean",
) -> torch.Tensor:
    """Sum causal prompt attention without materializing Q-head SxS attention."""
    if query.dim() != 4 or key.dim() != 4:
        raise ValueError("prefill query/key must be rank-4 tensors")
    batch, query_heads, sequence, head_dim = query.shape
    key_batch, kv_heads, key_sequence, key_dim = key.shape
    if batch != key_batch or sequence != key_sequence or head_dim != key_dim:
        raise ValueError("prefill query/key shapes are incompatible")
    if query_heads % kv_heads:
        raise ValueError("query heads must divide evenly across physical KV heads")
    chunk_size = int(query_chunk_size)
    if chunk_size < 1:
        raise ValueError("query_chunk_size must be positive")

    groups = query_heads // kv_heads
    expanded_key = key[:, :, None, :, :].expand(-1, -1, groups, -1, -1)
    expanded_key = expanded_key.reshape(batch, query_heads, sequence, head_dim).float()
    cumulative = torch.zeros(batch, kv_heads, sequence, dtype=torch.float32, device=query.device)
    for start in range(0, sequence, chunk_size):
        end = min(sequence, start + chunk_size)
        logits = torch.matmul(query[:, :, start:end, :].float(), expanded_key.transpose(2, 3))
        logits = logits * float(scaling)
        logits, valid_rows = _chunk_mask(logits, query_start=start, attention_mask=attention_mask)
        probabilities = torch.softmax(logits, dim=-1, dtype=torch.float32)
        probabilities = torch.where(valid_rows, probabilities, torch.zeros_like(probabilities))
        grouped = aggregate_query_head_probabilities(probabilities, kv_heads, reduction=reduction)
        cumulative += grouped.sum(dim=2)
    if not torch.isfinite(cumulative).all() or not torch.any(cumulative > 0):
        raise RuntimeError("chunked H2O prefill produced non-finite or all-zero scores")
    return cumulative

"""Explicit small-prompt H2O prefill reference implementation."""
from __future__ import annotations

from typing import Sequence

import torch


def explicit_prefill_attention_scores(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    scaling: float,
    attention_mask: torch.Tensor | None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Materialize full causal prompt attention for validation only."""
    if query.dim() != 4 or key.dim() != 4:
        raise ValueError("reference prefill query/key must be rank-4")
    batch, query_heads, sequence, head_dim = query.shape
    key_batch, kv_heads, key_sequence, key_dim = key.shape
    if batch != key_batch or sequence != key_sequence or head_dim != key_dim or query_heads % kv_heads:
        raise ValueError("reference prefill Qwen GQA shapes are incompatible")
    groups = query_heads // kv_heads
    expanded_key = key.float().repeat_interleave(groups, dim=1)
    logits = torch.matmul(query.float(), expanded_key.transpose(-2, -1)) * float(scaling)
    query_positions = torch.arange(sequence, device=logits.device)
    key_positions = torch.arange(sequence, device=logits.device)
    allowed = key_positions.view(1, 1, 1, -1) <= query_positions.view(1, 1, -1, 1)
    allowed = allowed.expand(batch, 1, -1, -1)
    additive = None
    if attention_mask is not None:
        mask = attention_mask.to(device=logits.device)
        if mask.dim() == 2:
            if tuple(mask.shape) != (batch, sequence):
                raise ValueError("2D reference mask must be [batch, sequence]")
            valid = mask.to(dtype=torch.bool)
            allowed = allowed & valid[:, None, None, :] & valid[:, None, :, None]
        elif mask.dim() == 4:
            mask = mask[..., :sequence, :sequence]
            if mask.dtype == torch.bool:
                allowed = allowed & mask
            else:
                additive = mask.to(dtype=logits.dtype)
                allowed = allowed & torch.isfinite(additive) & (additive > torch.finfo(additive.dtype).min / 2)
        else:
            raise ValueError("reference prefill mask must be rank 2 or 4")
    masked = logits + additive if additive is not None else logits
    masked = masked.masked_fill(~allowed, float("-inf"))
    valid_rows = allowed.any(dim=-1, keepdim=True)
    masked = torch.where(valid_rows, masked, torch.zeros_like(masked))
    probabilities = torch.softmax(masked, dim=-1, dtype=torch.float32)
    probabilities = torch.where(valid_rows, probabilities, torch.zeros_like(probabilities))
    grouped = probabilities.reshape(batch, kv_heads, groups, sequence, sequence)
    if reduction == "mean":
        grouped = grouped.mean(dim=2)
    elif reduction == "sum":
        grouped = grouped.sum(dim=2)
    else:
        raise ValueError(f"unsupported GQA reduction: {reduction}")
    cumulative = grouped.sum(dim=2)
    if not torch.isfinite(cumulative).all() or not torch.any(cumulative > 0):
        raise RuntimeError("explicit H2O prefill reference produced invalid scores")
    return cumulative


def reference_initial_keep_indices(
    scores: torch.Tensor,
    *,
    heavy_budget: int,
    recent_budget: int,
    positions: Sequence[int] | None = None,
) -> torch.Tensor:
    """Independent deterministic initial selection for [layer, KV-head, token]."""
    if scores.dim() != 3:
        raise ValueError("reference selection scores must be [layer, kv_head, token]")
    sequence = int(scores.shape[-1])
    logical = list(range(sequence)) if positions is None else [int(value) for value in positions]
    if len(logical) != sequence or len(set(logical)) != sequence:
        raise ValueError("reference selection positions are invalid")
    heavy_budget = int(heavy_budget)
    recent_budget = int(recent_budget)
    budget = heavy_budget + recent_budget
    if heavy_budget < 0 or recent_budget < 0 or budget < 1:
        raise ValueError("reference heavy/recent budgets are invalid")
    rows = []
    for layer in range(int(scores.shape[0])):
        head_rows = []
        for head in range(int(scores.shape[1])):
            vector = scores[layer, head].detach().float()
            if not torch.isfinite(vector).all() or not torch.any(vector > 0):
                raise RuntimeError("reference selection scores are non-finite or all zero")
            if sequence <= budget:
                selected = list(logical)
            else:
                recent_local = sorted(range(sequence), key=lambda index: logical[index], reverse=True)[:recent_budget]
                recent_local = sorted(recent_local, key=lambda index: logical[index])
                recent_set = set(recent_local)
                heavy_candidates = [index for index in range(sequence) if index not in recent_set]
                heavy_local = sorted(
                    heavy_candidates,
                    key=lambda index: (-float(vector[index].item()), logical[index]),
                )[:heavy_budget]
                heavy_local = sorted(heavy_local, key=lambda index: logical[index])
                selected = [logical[index] for index in heavy_local + recent_local]
            if len(selected) != min(sequence, budget) or len(set(selected)) != len(selected):
                raise RuntimeError("reference initial selection is not disjoint or budget bounded")
            head_rows.append(selected)
        rows.append(head_rows)
    return torch.tensor(rows, dtype=torch.long)

"""Memory-bounded current-query attention score collection for Qwen GQA."""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ScoreCollectionSummary:
    query_heads: int
    kv_heads: int
    query_heads_per_kv_head: int
    aggregation: str
    key_length: int
    nonzero_rate: float
    score_mean: float
    score_std: float
    score_min: float
    score_max: float

    def to_dict(self) -> dict:
        return {
            "query_heads": self.query_heads,
            "kv_heads": self.kv_heads,
            "query_heads_per_kv_head": self.query_heads_per_kv_head,
            "aggregation": self.aggregation,
            "key_length": self.key_length,
            "nonzero_rate": self.nonzero_rate,
            "score_mean": self.score_mean,
            "score_std": self.score_std,
            "score_min": self.score_min,
            "score_max": self.score_max,
        }


def query_head_to_kv_head_map(num_query_heads: int, num_kv_heads: int) -> torch.Tensor:
    num_query_heads = int(num_query_heads)
    num_kv_heads = int(num_kv_heads)
    if num_query_heads < 1 or num_kv_heads < 1:
        raise ValueError("query and KV head counts must be positive")
    if num_query_heads % num_kv_heads:
        raise ValueError("Qwen GQA requires query heads to divide evenly across KV heads")
    group_size = num_query_heads // num_kv_heads
    return torch.arange(num_query_heads, dtype=torch.long) // group_size


def aggregate_query_head_probabilities(
    probabilities: torch.Tensor,
    num_kv_heads: int,
    reduction: str = "mean",
) -> torch.Tensor:
    """Reduce [batch, query_heads, query, key] probabilities to KV heads."""
    if probabilities.dim() != 4:
        raise ValueError("attention probabilities must be [batch, query_heads, query, key]")
    batch, query_heads, query_length, key_length = probabilities.shape
    if query_heads % int(num_kv_heads):
        raise ValueError("query heads do not divide evenly across KV heads")
    groups = query_heads // int(num_kv_heads)
    grouped = probabilities.reshape(batch, int(num_kv_heads), groups, query_length, key_length)
    if reduction == "mean":
        return grouped.mean(dim=2)
    if reduction == "sum":
        return grouped.sum(dim=2)
    raise ValueError(f"unsupported GQA aggregation: {reduction}")


def _apply_attention_mask(logits: torch.Tensor, attention_mask: torch.Tensor | None) -> torch.Tensor:
    if attention_mask is None:
        return logits
    mask = attention_mask[..., -logits.shape[-2] :, -logits.shape[-1] :]
    if mask.dtype == torch.bool:
        return logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
    return logits + mask.to(device=logits.device, dtype=logits.dtype)


def collect_current_query_scores(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    scaling: float,
    attention_mask: torch.Tensor | None,
    reduction: str = "mean",
) -> tuple[torch.Tensor, ScoreCollectionSummary]:
    """Collect softmax probabilities for one query without a square matrix.

    Query is [batch, query_heads, 1, head_dim] and key is
    [batch, kv_heads, key_length, head_dim]. Returned scores are float32 with
    shape [batch, kv_heads, key_length].
    """
    if query.dim() != 4 or key.dim() != 4:
        raise ValueError("query/key must be rank-4 attention tensors")
    if int(query.shape[2]) != 1:
        raise ValueError("strict H2O collector only accepts the current decode query")
    if int(query.shape[0]) != int(key.shape[0]) or int(query.shape[-1]) != int(key.shape[-1]):
        raise ValueError("query/key batch or head dimension mismatch")
    query_heads = int(query.shape[1])
    kv_heads = int(key.shape[1])
    if query_heads % kv_heads:
        raise ValueError("query heads do not divide evenly across KV heads")
    groups = query_heads // kv_heads

    expanded_key = key[:, :, None, :, :].expand(-1, -1, groups, -1, -1)
    expanded_key = expanded_key.reshape(key.shape[0], query_heads, key.shape[2], key.shape[3])
    logits = torch.matmul(query.float(), expanded_key.float().transpose(2, 3)) * float(scaling)
    logits = _apply_attention_mask(logits, attention_mask)
    probabilities = torch.softmax(logits, dim=-1, dtype=torch.float32)
    grouped = aggregate_query_head_probabilities(probabilities, kv_heads, reduction=reduction)
    scores = grouped[:, :, -1, :].contiguous()
    if scores.numel() == 0 or not torch.isfinite(scores).all():
        raise RuntimeError("H2O side-channel produced empty or non-finite scores")
    if not torch.any(scores > 0):
        raise RuntimeError("H2O side-channel produced all-zero scores")
    summary = ScoreCollectionSummary(
        query_heads=query_heads,
        kv_heads=kv_heads,
        query_heads_per_kv_head=groups,
        aggregation=reduction,
        key_length=int(key.shape[2]),
        nonzero_rate=float((scores > 0).float().mean().item()),
        score_mean=float(scores.mean().item()),
        score_std=float(scores.std(unbiased=False).item()),
        score_min=float(scores.min().item()),
        score_max=float(scores.max().item()),
    )
    return scores, summary

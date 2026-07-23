"""Backend-independent state primitives for paper-style H2O prefill."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch


PAPER_STYLE_FULL_PROMPT = "paper_style_full_prompt"
ONLINE_TOKENWISE_LEGACY = "online_tokenwise_legacy"
H2O_PREFILL_MODES = {PAPER_STYLE_FULL_PROMPT, ONLINE_TOKENWISE_LEGACY}


@dataclass(frozen=True)
class H2OInitialSelection:
    keep_local_indices: tuple[int, ...]
    heavy_local_indices: tuple[int, ...]
    recent_local_indices: tuple[int, ...]
    evicted_local_indices: tuple[int, ...]
    tie_present: bool


def select_heavy_recent_indices(
    positions: Sequence[int],
    scores: torch.Tensor,
    *,
    heavy_count: int,
    recent_count: int,
    context: str,
) -> H2OInitialSelection:
    """Select disjoint heavy and recent entries with an explicit tie rule."""
    logical_positions = [int(position) for position in positions]
    heavy_count = int(heavy_count)
    recent_count = int(recent_count)
    if scores.dim() != 1 or int(scores.numel()) != len(logical_positions):
        raise RuntimeError(f"{context}: score and position lengths differ")
    if heavy_count < 0 or recent_count < 0 or heavy_count + recent_count < 1:
        raise RuntimeError(f"{context}: invalid heavy/recent budgets")
    if len(set(logical_positions)) != len(logical_positions):
        raise RuntimeError(f"{context}: duplicate logical positions")
    if scores.numel() == 0 or not torch.isfinite(scores).all():
        raise RuntimeError(f"{context}: scores are empty or non-finite")
    if torch.any(scores < 0) or not torch.any(scores > 0):
        raise RuntimeError(f"{context}: scores must be non-negative and non-zero")

    budget = heavy_count + recent_count
    if len(logical_positions) <= budget:
        all_indices = tuple(range(len(logical_positions)))
        return H2OInitialSelection(all_indices, (), all_indices, (), False)

    recent = sorted(
        range(len(logical_positions)),
        key=lambda index: logical_positions[index],
        reverse=True,
    )[:recent_count]
    recent = sorted(recent, key=lambda index: logical_positions[index])
    recent_set = set(recent)
    heavy_candidates = [index for index in range(len(logical_positions)) if index not in recent_set]
    candidate_values = [float(scores[index].item()) for index in heavy_candidates]
    tie_present = len(candidate_values) != len(set(candidate_values))
    heavy = sorted(
        heavy_candidates,
        key=lambda index: (-float(scores[index].item()), logical_positions[index]),
    )[:heavy_count]
    heavy = sorted(heavy, key=lambda index: logical_positions[index])

    keep = heavy + recent
    if len(keep) != budget or len(set(keep)) != len(keep):
        raise RuntimeError(f"{context}: heavy/recent selection is not disjoint or does not fill budget")
    evicted = sorted(set(range(len(logical_positions))) - set(keep))
    return H2OInitialSelection(
        tuple(keep),
        tuple(heavy),
        tuple(recent),
        tuple(evicted),
        tie_present,
    )


def accumulate_prefill_query_row(
    cumulative_scores: torch.Tensor | None,
    current_query_scores: torch.Tensor,
    *,
    context: str,
) -> torch.Tensor:
    """Append one key slot and add one normalized causal query row."""
    if current_query_scores.dim() != 3:
        raise RuntimeError(f"{context}: current query scores must be [batch, kv_head, key]")
    row = current_query_scores.detach().float()
    if row.numel() == 0 or not torch.isfinite(row).all() or not torch.any(row > 0):
        raise RuntimeError(f"{context}: current query scores are empty, non-finite, or all zero")
    if cumulative_scores is None:
        if int(row.shape[-1]) != 1:
            raise RuntimeError(f"{context}: first prompt query must have one visible key")
        return row.clone()
    previous = cumulative_scores.detach().float()
    if tuple(previous.shape[:2]) != tuple(row.shape[:2]):
        raise RuntimeError(f"{context}: cumulative/current batch or KV-head shape differs")
    if int(row.shape[-1]) != int(previous.shape[-1]) + 1:
        raise RuntimeError(f"{context}: prompt score row is not the next causal prefix")
    updated = torch.cat((previous + row[..., :-1], row[..., -1:].clone()), dim=-1)
    if not torch.isfinite(updated).all() or not torch.any(updated > 0):
        raise RuntimeError(f"{context}: accumulated prompt scores are invalid")
    return updated

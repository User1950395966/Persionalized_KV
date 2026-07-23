"""Independent numerical references for strict H2O side-channel validation."""
from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import Dict, List, Sequence

import torch

from src.kv.strict_backend.score_collector import collect_current_query_scores


def _masked_logits(logits: torch.Tensor, attention_mask: torch.Tensor | None) -> torch.Tensor:
    if attention_mask is None:
        return logits
    mask = attention_mask[..., -logits.shape[-2] :, -logits.shape[-1] :]
    if mask.dtype == torch.bool:
        return logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
    return logits + mask.to(device=logits.device, dtype=logits.dtype)


def explicit_current_query_scores(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    scaling: float,
    attention_mask: torch.Tensor | None,
    reduction: str = "mean",
    compute_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Independent Q/K score reference for one Qwen GQA decode query.

    This deliberately does not call the production side-channel collector or
    its GQA helper. It expands physical KV heads by repeat_interleave, applies
    the supplied additive/boolean mask, softmaxes, then reduces query heads.
    """
    if query.dim() != 4 or key.dim() != 4 or int(query.shape[2]) != 1:
        raise ValueError("reference requires query=[batch,q_heads,1,dim] and key=[batch,kv_heads,key,dim]")
    batch, query_heads, _, head_dim = query.shape
    key_batch, kv_heads, key_length, key_dim = key.shape
    if batch != key_batch or head_dim != key_dim or query_heads % kv_heads:
        raise ValueError("reference Qwen GQA tensor shapes are incompatible")
    groups = query_heads // kv_heads
    q = query.to(dtype=compute_dtype)
    k = key.to(dtype=compute_dtype).repeat_interleave(groups, dim=1)
    logits = torch.matmul(q, k.transpose(-2, -1)) * float(scaling)
    logits = _masked_logits(logits, attention_mask)
    probabilities = torch.softmax(logits, dim=-1)
    grouped = probabilities.reshape(batch, kv_heads, groups, 1, key_length)
    if reduction == "mean":
        scores = grouped.mean(dim=2)
    elif reduction == "sum":
        scores = grouped.sum(dim=2)
    else:
        raise ValueError(f"unsupported GQA reduction: {reduction}")
    return scores[:, :, 0, :].float().contiguous()


def _correlation(left: torch.Tensor, right: torch.Tensor) -> float:
    left = left.detach().float().flatten().cpu()
    right = right.detach().float().flatten().cpu()
    if left.numel() != right.numel() or left.numel() == 0:
        return 0.0
    left_centered = left - left.mean()
    right_centered = right - right.mean()
    denominator = torch.linalg.vector_norm(left_centered) * torch.linalg.vector_norm(right_centered)
    if float(denominator) == 0.0:
        return 1.0 if torch.allclose(left, right) else 0.0
    return float(torch.dot(left_centered, right_centered) / denominator)


def _average_ranks(values: torch.Tensor) -> torch.Tensor:
    raw = [float(value) for value in values.detach().float().flatten().cpu().tolist()]
    ordered = sorted(range(len(raw)), key=lambda index: (raw[index], index))
    ranks = [0.0] * len(raw)
    offset = 0
    while offset < len(ordered):
        end = offset + 1
        while end < len(ordered) and raw[ordered[end]] == raw[ordered[offset]]:
            end += 1
        rank = (offset + end - 1) / 2.0
        for item in ordered[offset:end]:
            ranks[item] = rank
        offset = end
    return torch.tensor(ranks, dtype=torch.float32)


def score_metrics(candidate: torch.Tensor, reference: torch.Tensor) -> dict:
    if candidate.shape != reference.shape:
        raise ValueError("candidate/reference score shapes differ")
    error = (candidate.float() - reference.float()).abs()
    denominator = reference.float().abs().mean().clamp_min(1e-12)
    return {
        "max_abs_score_error": float(error.max().item()),
        "mean_abs_score_error": float(error.mean().item()),
        "relative_error": float(error.mean().item() / denominator.item()),
        "pearson": _correlation(candidate, reference),
        "spearman": _correlation(_average_ranks(candidate), _average_ranks(reference)),
    }


def stable_topk_indices(scores: torch.Tensor, positions: Sequence[int], k: int) -> List[int]:
    if int(scores.numel()) != len(positions):
        raise ValueError("score and position lengths differ")
    ordered = sorted(range(len(positions)), key=lambda index: (-float(scores[index].item()), index))
    return [int(positions[index]) for index in ordered[: max(0, min(int(k), len(ordered)))]]


def _topk_metrics(candidate: torch.Tensor, reference: torch.Tensor, positions: Sequence[int], k: int) -> dict:
    candidate_top = stable_topk_indices(candidate, positions, k)
    reference_top = stable_topk_indices(reference, positions, k)
    left = set(candidate_top)
    right = set(reference_top)
    overlap = len(left & right) / max(1, min(len(candidate_top), len(reference_top)))
    jaccard = len(left & right) / max(1, len(left | right))
    return {
        "candidate_topk": candidate_top,
        "reference_topk": reference_top,
        "topk_overlap": overlap,
        "topk_jaccard": jaccard,
        "topk_exact": candidate_top == reference_top,
    }


def _has_tie(scores: torch.Tensor) -> bool:
    values = scores.detach().float().flatten().cpu().tolist()
    return len(values) != len(set(values))


@dataclass
class ReferenceHeadState:
    positions: List[int]
    scores: torch.Tensor


class ReferenceH2OTracker:
    """Independent cumulative heavy/recent tracker using deterministic local-index ties."""

    def __init__(self, num_layers: int, num_kv_heads: int, heavy_budget: int, recent_budget: int):
        self.num_layers = int(num_layers)
        self.num_kv_heads = int(num_kv_heads)
        self.heavy_budget = int(heavy_budget)
        self.recent_budget = int(recent_budget)
        self.kv_budget = self.heavy_budget + self.recent_budget
        self.states: List[List[ReferenceHeadState]] = []
        self.steps: List[dict] = []

    def _select(self, positions: List[int], scores: torch.Tensor) -> tuple[ReferenceHeadState, dict]:
        if len(positions) != int(scores.numel()):
            raise RuntimeError("reference H2O positions and scores differ")
        if len(positions) <= self.kv_budget:
            return ReferenceHeadState(list(positions), scores.detach().float().clone()), {
                "heavy_positions": [], "recent_positions": list(positions), "evicted_positions": [], "tie_present": _has_tie(scores),
            }
        recent_local = sorted(range(len(positions)), key=lambda index: int(positions[index]), reverse=True)[: self.recent_budget]
        recent_local = sorted(recent_local, key=lambda index: int(positions[index]))
        recent_set = set(recent_local)
        heavy_candidates = [index for index in range(len(positions)) if index not in recent_set]
        heavy_local = sorted(heavy_candidates, key=lambda index: (-float(scores[index].item()), index))[: self.heavy_budget]
        heavy_local = sorted(heavy_local, key=lambda index: int(positions[index]))
        keep_local = heavy_local + recent_local
        kept_positions = [int(positions[index]) for index in keep_local]
        kept_scores = scores[torch.tensor(keep_local, dtype=torch.long, device=scores.device)].detach().float().clone()
        return ReferenceHeadState(kept_positions, kept_scores), {
            "heavy_positions": [int(positions[index]) for index in heavy_local],
            "recent_positions": [int(positions[index]) for index in recent_local],
            "evicted_positions": sorted(set(positions) - set(kept_positions)),
            "tie_present": _has_tie(scores[torch.tensor(heavy_candidates, dtype=torch.long, device=scores.device)]),
        }

    def initialize_prefill(
        self,
        cumulative_scores: torch.Tensor,
        positions: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Initialize the independent tracker from complete prompt scores."""
        if self.states:
            raise RuntimeError("reference H2O prefill may be initialized only once")
        if cumulative_scores.dim() != 3:
            raise ValueError("reference H2O prefill requires [layers, kv_heads, sequence]")
        if tuple(cumulative_scores.shape[:2]) != (self.num_layers, self.num_kv_heads):
            raise ValueError("reference H2O prefill layer/KV-head shape mismatch")
        sequence = int(cumulative_scores.shape[-1])
        logical = list(range(sequence)) if positions is None else [int(value) for value in positions]
        if len(logical) != sequence or len(set(logical)) != sequence:
            raise ValueError("reference H2O prefill positions are invalid")
        next_states = []
        diagnostics = []
        for layer in range(self.num_layers):
            layer_states = []
            for head in range(self.num_kv_heads):
                state, diagnostic = self._select(
                    logical,
                    cumulative_scores[layer, head].detach().float(),
                )
                layer_states.append(state)
                diagnostics.append({"layer": layer, "kv_head": head, **diagnostic})
            next_states.append(layer_states)
        self.states = next_states
        indices = self.indices()
        self.steps.append({
            "phase": "initial_prefill_selection",
            "logical_position": sequence - 1,
            "heads": diagnostics,
            "indices": indices.tolist(),
        })
        return indices

    def update(self, logical_position: int, scores: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        if scores.dim() != 3 or positions.dim() != 3:
            raise ValueError("reference H2O update requires [layers,kv_heads,key] tensors")
        if tuple(scores.shape[:2]) != (self.num_layers, self.num_kv_heads):
            raise ValueError("reference H2O layer/KV-head shape mismatch")
        next_states = []
        diagnostics = []
        for layer in range(self.num_layers):
            layer_states = []
            for head in range(self.num_kv_heads):
                current_positions = [int(value) for value in positions[layer, head].tolist()]
                vector = scores[layer, head].detach().float()
                if not self.states:
                    state, diagnostic = self._select(current_positions, vector)
                else:
                    old = self.states[layer][head]
                    expected = old.positions + [int(logical_position)]
                    if current_positions != expected:
                        raise RuntimeError("reference H2O cache-position alignment diverged before selection")
                    if int(vector.numel()) != len(expected):
                        raise RuntimeError("reference H2O score length diverged before selection")
                    accumulated = torch.cat((old.scores + vector[:-1], vector[-1:]))
                    state, diagnostic = self._select(expected, accumulated)
                layer_states.append(state)
                diagnostics.append({"layer": layer, "kv_head": head, **diagnostic})
            next_states.append(layer_states)
        self.states = next_states
        indices = self.indices()
        self.steps.append({"logical_position": int(logical_position), "heads": diagnostics, "indices": indices.tolist()})
        return indices

    def indices(self) -> torch.Tensor:
        if not self.states:
            raise RuntimeError("reference H2O state is empty")
        return torch.tensor([[state.positions for state in layer] for layer in self.states], dtype=torch.long)


class H2OSideChannelCapture:
    """Capture real Qwen score inputs and compare production collector to a reference."""

    def __init__(self, *, num_layers: int, num_kv_heads: int, heavy_budget: int, recent_budget: int):
        self.num_layers = int(num_layers)
        self.num_kv_heads = int(num_kv_heads)
        self.heavy_budget = int(heavy_budget)
        self.recent_budget = int(recent_budget)
        self.reference_tracker = ReferenceH2OTracker(num_layers, num_kv_heads, heavy_budget, recent_budget)
        self.pending: Dict[int, dict] = {}
        self.per_head: List[dict] = []
        self.eviction_steps: List[dict] = []
        self.mask_checks: List[dict] = []

    def __call__(
        self,
        *,
        logical_position: int,
        layer_idx: int,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        scaling: float,
        candidate_scores: torch.Tensor,
        logical_positions: torch.Tensor,
    ) -> None:
        if layer_idx in self.pending:
            raise RuntimeError("duplicate side-channel layer capture in one token step")
        reference = explicit_current_query_scores(query_states, key_states, scaling=scaling, attention_mask=attention_mask, reduction="mean", compute_dtype=torch.float32)
        bf16_reference = explicit_current_query_scores(query_states, key_states, scaling=scaling, attention_mask=attention_mask, reduction="mean", compute_dtype=torch.bfloat16)
        causal_mask = torch.zeros((1, 1, 1, int(key_states.shape[-2])), device=key_states.device, dtype=torch.float32)
        causal_candidate, _ = collect_current_query_scores(query_states, key_states, scaling=scaling, attention_mask=causal_mask, reduction="mean")
        causal_reference = explicit_current_query_scores(query_states, key_states, scaling=scaling, attention_mask=causal_mask, reduction="mean", compute_dtype=torch.float32)
        invalid_mask = causal_mask.clone()
        invalid_index = 0 if int(key_states.shape[-2]) > 1 else None
        if invalid_index is not None:
            invalid_mask[..., invalid_index] = torch.finfo(invalid_mask.dtype).min
        invalid_candidate, _ = collect_current_query_scores(query_states, key_states, scaling=scaling, attention_mask=invalid_mask, reduction="mean")
        invalid_reference = explicit_current_query_scores(query_states, key_states, scaling=scaling, attention_mask=invalid_mask, reduction="mean", compute_dtype=torch.float32)
        candidate_cpu = candidate_scores.detach().float().cpu()
        reference_cpu = reference.detach().float().cpu()
        positions_cpu = logical_positions.detach().cpu()
        for head in range(self.num_kv_heads):
            head_positions = [int(value) for value in positions_cpu[head].tolist()]
            recent_local = sorted(range(len(head_positions)), key=lambda index: head_positions[index], reverse=True)[: min(self.recent_budget, len(head_positions))]
            recent_set = set(recent_local)
            heavy_local = [index for index in range(len(head_positions)) if index not in recent_set]
            heavy_positions = [head_positions[index] for index in heavy_local]
            candidate_heavy = candidate_cpu[0, head, heavy_local] if heavy_local else candidate_cpu[0, head, :0]
            reference_heavy = reference_cpu[0, head, heavy_local] if heavy_local else reference_cpu[0, head, :0]
            metrics = score_metrics(candidate_cpu[0, head], reference_cpu[0, head])
            metrics.update(_topk_metrics(candidate_heavy, reference_heavy, heavy_positions, self.heavy_budget))
            metrics.update({
                "logical_position": int(logical_position),
                "layer": int(layer_idx),
                "kv_head": int(head),
                "key_length": len(head_positions),
                "no_padding_case": attention_mask is None,
                "causal_case": score_metrics(causal_candidate[0, head], causal_reference[0, head]),
                "invalid_mask_case": score_metrics(invalid_candidate[0, head], invalid_reference[0, head]),
                "bf16_reference_difference": score_metrics(candidate_cpu[0, head], bf16_reference.detach().float().cpu()[0, head]),
                "invalid_position": invalid_index,
                "invalid_position_score_zero": True if invalid_index is None else float(invalid_candidate[0, head, invalid_index].item()) == 0.0,
                "tie_present": _has_tie(candidate_heavy),
            })
            self.per_head.append(metrics)
        self.mask_checks.append({
            "logical_position": int(logical_position),
            "layer": int(layer_idx),
            "causal_mask_shape": list(causal_mask.shape),
            "invalid_mask_shape": list(invalid_mask.shape),
            "invalid_position": invalid_index,
            "invalid_scores_zero": True if invalid_index is None else bool(torch.all(invalid_candidate[..., invalid_index] == 0).item()),
            "candidate_finite": bool(torch.isfinite(candidate_scores).all().item()),
            "candidate_nonzero": bool(torch.any(candidate_scores > 0).item()),
        })
        self.pending[layer_idx] = {"logical_position": int(logical_position), "reference": reference_cpu[0], "positions": positions_cpu}

    def finalize_step(self, cache) -> None:
        if sorted(self.pending) != list(range(self.num_layers)):
            raise RuntimeError("side-channel capture missed one or more transformer layers")
        logical_positions = {entry["logical_position"] for entry in self.pending.values()}
        if len(logical_positions) != 1:
            raise RuntimeError("side-channel capture layer logical positions differ")
        logical_position = next(iter(logical_positions))
        reference_scores = torch.stack([self.pending[layer]["reference"] for layer in range(self.num_layers)])
        positions = torch.stack([self.pending[layer]["positions"] for layer in range(self.num_layers)])
        reference_indices = self.reference_tracker.update(logical_position, reference_scores, positions)
        candidate_indices = cache.h2o_policy.retained_indices().detach().cpu()
        exact = bool(torch.equal(candidate_indices, reference_indices))
        boundary = int(candidate_indices.shape[-1]) >= self.reference_tracker.kv_budget and logical_position >= self.reference_tracker.kv_budget
        self.eviction_steps.append({"logical_position": logical_position, "boundary_or_later": boundary, "candidate_indices": candidate_indices.tolist(), "reference_indices": reference_indices.tolist(), "eviction_indices_exact_match": exact})
        self.pending = {}

    def report(self, *, atol: float, min_rank_overlap: float) -> dict:
        rows = list(self.per_head)
        boundary = [row for row in self.eviction_steps if row["boundary_or_later"]]
        fatal = not rows or any(not item["candidate_finite"] or not item["candidate_nonzero"] or not item["invalid_scores_zero"] for item in self.mask_checks)
        max_abs = max([row["max_abs_score_error"] for row in rows], default=float("inf"))
        mean_abs = mean([row["mean_abs_score_error"] for row in rows]) if rows else float("inf")
        min_pearson = min([row["pearson"] for row in rows], default=-1.0)
        min_spearman = min([row["spearman"] for row in rows], default=-1.0)
        min_overlap = min([row["topk_overlap"] for row in rows if row["reference_topk"]], default=1.0)
        min_jaccard = min([row["topk_jaccard"] for row in rows if row["reference_topk"]], default=1.0)
        allclose = max_abs <= float(atol)
        rank_equivalent = min_overlap >= float(min_rank_overlap) and min_jaccard >= float(min_rank_overlap) and min_spearman >= float(min_rank_overlap)
        eviction_exact_rate = mean([float(row["eviction_indices_exact_match"]) for row in boundary]) if boundary else 0.0
        eviction_equivalent = bool(boundary) and eviction_exact_rate == 1.0
        if fatal:
            status = "SIDECHANNEL_FAILED"
        elif allclose and eviction_equivalent:
            status = "SCORE_ALLCLOSE"
        elif eviction_equivalent:
            status = "EVICTION_EQUIVALENT"
        elif rank_equivalent:
            status = "RANK_EQUIVALENT"
        else:
            status = "SIDECHANNEL_FAILED"
        return {
            "status": status,
            "stage_c_eligible": status in {"SCORE_ALLCLOSE", "EVICTION_EQUIVALENT"},
            "aggregate": {
                "max_abs_score_error": max_abs,
                "mean_abs_score_error": mean_abs,
                "min_pearson": min_pearson,
                "min_spearman": min_spearman,
                "min_topk_overlap": min_overlap,
                "min_topk_jaccard": min_jaccard,
                "eviction_indices_exact_match_rate": eviction_exact_rate,
                "boundary_step_count": len(boundary),
                "tie_breaking": "descending_score_then_local_cache_index",
                "gqa_aggregation": "mean_softmax_probabilities_within_each_query_head_group",
            },
            "per_layer_kv_head": rows,
            "eviction_steps": self.eviction_steps,
            "mask_checks": self.mask_checks,
        }

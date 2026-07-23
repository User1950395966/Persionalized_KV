"""Real-Qwen capture and reference comparison for paper-style H2O prefill."""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, Sequence

import torch

from src.kv.h2o_prefill_core import accumulate_prefill_query_row
from src.kv.strict_backend.h2o_prefill_collector import chunked_prefill_attention_scores
from src.kv.strict_backend.h2o_prefill_reference import (
    explicit_prefill_attention_scores,
    reference_initial_keep_indices,
)
from src.kv.strict_backend.sidechannel_validation import (
    ReferenceH2OTracker,
    explicit_current_query_scores,
    score_metrics,
    stable_topk_indices,
)


def _topk_overlap(
    candidate: torch.Tensor,
    reference: torch.Tensor,
    positions: Sequence[int],
    count: int,
) -> dict:
    candidate_top = stable_topk_indices(candidate, positions, count)
    reference_top = stable_topk_indices(reference, positions, count)
    left = set(candidate_top)
    right = set(reference_top)
    return {
        "candidate_topk": candidate_top,
        "reference_topk": reference_top,
        "topk_overlap": len(left & right) / max(1, min(len(left), len(right))),
        "topk_exact": candidate_top == reference_top,
    }


def _score_comparison(
    candidate: torch.Tensor,
    reference: torch.Tensor,
    *,
    atol: float,
    rtol: float,
) -> dict:
    """Report score error using the configured elementwise allclose contract."""
    metrics = score_metrics(candidate, reference)
    candidate_float = candidate.detach().float()
    reference_float = reference.detach().float()
    error = (candidate_float - reference_float).abs()
    tolerance = float(atol) + float(rtol) * reference_float.abs()
    if not torch.isfinite(error).all() or not torch.isfinite(tolerance).all():
        raise RuntimeError("prefill score comparison contains NaN/Inf")
    tolerance_ratio = error / tolerance.clamp_min(torch.finfo(torch.float32).tiny)
    metrics.update({
        "score_allclose": bool(torch.all(error <= tolerance).item()),
        "max_reference_abs": float(reference_float.abs().max().item()),
        "max_tolerance_ratio": float(tolerance_ratio.max().item()),
    })
    return metrics


class PaperPrefillValidationCapture:
    """Capture prompt Q/K and compare integrated scores and cache selections."""

    def __init__(
        self,
        *,
        prompt_length: int,
        num_layers: int,
        num_query_heads: int,
        num_kv_heads: int,
        heavy_budget: int,
        recent_budget: int,
    ):
        self.prompt_length = int(prompt_length)
        self.num_layers = int(num_layers)
        self.num_query_heads = int(num_query_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.heavy_budget = int(heavy_budget)
        self.recent_budget = int(recent_budget)
        if self.prompt_length < 1 or self.num_layers < 1 or self.num_kv_heads < 1:
            raise ValueError("paper prefill capture dimensions must be positive")
        if self.num_query_heads % self.num_kv_heads:
            raise ValueError("capture query heads must divide evenly across KV heads")
        self.query_rows: Dict[int, list[torch.Tensor]] = defaultdict(list)
        self.final_keys: Dict[int, torch.Tensor] = {}
        self.scaling: Dict[int, float] = {}
        self.candidate_prefill: list[torch.Tensor | None] = [None] * self.num_layers
        self.compute_device: torch.device | None = None
        self.pending_decode: Dict[int, dict] = {}
        self.decode_rows: list[dict] = []
        self.decode_selection_rows: list[dict] = []
        self.reference_tracker = ReferenceH2OTracker(
            self.num_layers,
            self.num_kv_heads,
            self.heavy_budget,
            self.recent_budget,
        )
        self.prefill_finalized = False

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
        logical_position = int(logical_position)
        layer_idx = int(layer_idx)
        if self.compute_device is None:
            self.compute_device = query_states.device
        if int(query_states.shape[1]) != self.num_query_heads or int(key_states.shape[1]) != self.num_kv_heads:
            raise RuntimeError("captured Qwen head counts do not match the validation configuration")
        self.scaling[layer_idx] = float(scaling)

        if logical_position < self.prompt_length:
            expected_key_length = logical_position + 1
            if int(key_states.shape[-2]) != expected_key_length:
                raise RuntimeError("paper-style prefill capture observed an early KV eviction")
            self.query_rows[layer_idx].append(query_states.detach().cpu().clone())
            self.final_keys[layer_idx] = key_states.detach().cpu().clone()
            previous = self.candidate_prefill[layer_idx]
            self.candidate_prefill[layer_idx] = accumulate_prefill_query_row(
                previous,
                candidate_scores.detach().cpu(),
                context=f"validation/layer={layer_idx}/query={logical_position}",
            )
            return

        reference = explicit_current_query_scores(
            query_states,
            key_states,
            scaling=float(scaling),
            attention_mask=attention_mask,
            reduction="mean",
            compute_dtype=torch.float32,
        )
        if layer_idx in self.pending_decode:
            raise RuntimeError("duplicate decode capture for one transformer layer")
        self.pending_decode[layer_idx] = {
            "logical_position": logical_position,
            "candidate": candidate_scores.detach().float().cpu(),
            "reference": reference.detach().float().cpu(),
            "positions": logical_positions.detach().cpu(),
        }

    def finalize_prefill(
        self,
        cache,
        *,
        case_name: str,
        chunk_sizes: Iterable[int],
        atol: float,
        rtol: float,
    ) -> dict:
        if self.prefill_finalized:
            raise RuntimeError("paper-style prefill capture may be finalized only once")
        expected_layers = list(range(self.num_layers))
        if sorted(self.query_rows) != expected_layers or sorted(self.final_keys) != expected_layers:
            raise RuntimeError("paper-style capture missed one or more prompt layers")
        if any(len(self.query_rows[layer]) != self.prompt_length for layer in expected_layers):
            raise RuntimeError("paper-style capture missed one or more prompt query rows")
        if any(scores is None for scores in self.candidate_prefill):
            raise RuntimeError("integrated prompt score accumulation is incomplete")
        if self.compute_device is None:
            raise RuntimeError("paper-style capture has no compute device")

        candidate_stack = torch.stack([scores[0] for scores in self.candidate_prefill])
        reference_layers = []
        chunk_layers: dict[int, list[torch.Tensor]] = {int(size): [] for size in chunk_sizes}
        score_rows = []
        chunk_rows = []
        for layer in expected_layers:
            query = torch.cat(self.query_rows[layer], dim=2).to(self.compute_device)
            key = self.final_keys[layer].to(self.compute_device)
            reference = explicit_prefill_attention_scores(
                query,
                key,
                scaling=self.scaling[layer],
                attention_mask=None,
            ).cpu()
            reference_layers.append(reference[0])
            candidate = candidate_stack[layer]
            positions = list(range(self.prompt_length - self.recent_budget))
            for head in range(self.num_kv_heads):
                metrics = _score_comparison(
                    candidate[head], reference[0, head], atol=atol, rtol=rtol
                )
                heavy_limit = max(0, self.prompt_length - self.recent_budget)
                topk = _topk_overlap(
                    candidate[head, :heavy_limit],
                    reference[0, head, :heavy_limit],
                    positions,
                    self.heavy_budget,
                )
                score_rows.append({
                    "case": case_name,
                    "implementation": "integrated_query_chunk_1",
                    "query_chunk_size": 1,
                    "layer": layer,
                    "kv_head": head,
                    **metrics,
                    **topk,
                })

            for chunk_size in chunk_layers:
                chunked = chunked_prefill_attention_scores(
                    query,
                    key,
                    scaling=self.scaling[layer],
                    attention_mask=None,
                    query_chunk_size=chunk_size,
                ).cpu()
                chunk_layers[chunk_size].append(chunked[0])
                for head in range(self.num_kv_heads):
                    metrics = _score_comparison(
                        chunked[0, head], reference[0, head], atol=atol, rtol=rtol
                    )
                    heavy_limit = max(0, self.prompt_length - self.recent_budget)
                    topk = _topk_overlap(
                        chunked[0, head, :heavy_limit],
                        reference[0, head, :heavy_limit],
                        positions,
                        self.heavy_budget,
                    )
                    chunk_rows.append({
                        "case": case_name,
                        "implementation": "memory_safe_query_chunk",
                        "query_chunk_size": chunk_size,
                        "layer": layer,
                        "kv_head": head,
                        **metrics,
                        **topk,
                    })
            del query, key

        reference_stack = torch.stack(reference_layers)
        candidate_indices = cache.h2o_policy.retained_indices().detach().cpu()
        reference_indices = reference_initial_keep_indices(
            reference_stack,
            heavy_budget=self.heavy_budget,
            recent_budget=self.recent_budget,
        )
        tracker_indices = self.reference_tracker.initialize_prefill(reference_stack)
        if not torch.equal(reference_indices, tracker_indices):
            raise RuntimeError("independent reference selectors disagree on initial H2O indices")

        selection_rows = []
        for layer in expected_layers:
            for head in range(self.num_kv_heads):
                selection_rows.append({
                    "case": case_name,
                    "layer": layer,
                    "kv_head": head,
                    "candidate_indices": candidate_indices[layer, head].tolist(),
                    "reference_indices": reference_indices[layer, head].tolist(),
                    "exact_match": bool(torch.equal(
                        candidate_indices[layer, head], reference_indices[layer, head]
                    )),
                })

        chunk_selection = []
        for chunk_size, layers in chunk_layers.items():
            indices = reference_initial_keep_indices(
                torch.stack(layers),
                heavy_budget=self.heavy_budget,
                recent_budget=self.recent_budget,
            )
            chunk_selection.append({
                "case": case_name,
                "query_chunk_size": chunk_size,
                "reference_indices_exact": bool(torch.equal(indices, reference_indices)),
            })

        all_score_rows = score_rows + chunk_rows
        self.prefill_finalized = True
        return {
            "case": case_name,
            "prompt_length": self.prompt_length,
            "score_rows": score_rows,
            "chunk_rows": chunk_rows,
            "selection_rows": selection_rows,
            "chunk_selection": chunk_selection,
            "max_abs_score_error": max(row["max_abs_score_error"] for row in all_score_rows),
            "mean_abs_score_error": sum(row["mean_abs_score_error"] for row in all_score_rows) / len(all_score_rows),
            "max_reference_abs": max(row["max_reference_abs"] for row in all_score_rows),
            "max_tolerance_ratio": max(row["max_tolerance_ratio"] for row in all_score_rows),
            "min_pearson": min(row["pearson"] for row in all_score_rows),
            "min_spearman": min(row["spearman"] for row in all_score_rows),
            "min_topk_overlap": min(row["topk_overlap"] for row in all_score_rows),
            "score_allclose": all(row["score_allclose"] for row in all_score_rows),
            "topk_exact": all(row["topk_exact"] for row in all_score_rows),
            "initial_selection_exact": all(row["exact_match"] for row in selection_rows),
            "chunk_size_invariant": all(row["reference_indices_exact"] for row in chunk_selection),
            "candidate_score_shape": list(candidate_stack.shape),
            "reference_score_shape": list(reference_stack.shape),
        }

    def finalize_decode_step(self, cache, *, case_name: str) -> None:
        if not self.prefill_finalized:
            raise RuntimeError("decode validation cannot run before prefill reference validation")
        if sorted(self.pending_decode) != list(range(self.num_layers)):
            raise RuntimeError("decode capture missed one or more transformer layers")
        logical_positions = {row["logical_position"] for row in self.pending_decode.values()}
        if len(logical_positions) != 1:
            raise RuntimeError("decode capture logical positions differ across layers")
        logical_position = next(iter(logical_positions))
        references = torch.stack([
            self.pending_decode[layer]["reference"][0]
            for layer in range(self.num_layers)
        ])
        positions = torch.stack([
            self.pending_decode[layer]["positions"]
            for layer in range(self.num_layers)
        ])
        expected_indices = self.reference_tracker.update(logical_position, references, positions)
        candidate_indices = cache.h2o_policy.retained_indices().detach().cpu()

        for layer in range(self.num_layers):
            row = self.pending_decode[layer]
            for head in range(self.num_kv_heads):
                metrics = score_metrics(row["candidate"][0, head], row["reference"][0, head])
                self.decode_rows.append({
                    "case": case_name,
                    "logical_position": logical_position,
                    "layer": layer,
                    "kv_head": head,
                    **metrics,
                })
                self.decode_selection_rows.append({
                    "case": case_name,
                    "logical_position": logical_position,
                    "layer": layer,
                    "kv_head": head,
                    "candidate_indices": candidate_indices[layer, head].tolist(),
                    "reference_indices": expected_indices[layer, head].tolist(),
                    "exact_match": bool(torch.equal(
                        candidate_indices[layer, head], expected_indices[layer, head]
                    )),
                })
        self.pending_decode = {}

    def decode_report(self) -> dict:
        if not self.decode_rows or not self.decode_selection_rows:
            raise RuntimeError("decode regression did not capture any steps")
        return {
            "score_rows": list(self.decode_rows),
            "selection_rows": list(self.decode_selection_rows),
            "max_abs_score_error": max(row["max_abs_score_error"] for row in self.decode_rows),
            "mean_abs_score_error": sum(row["mean_abs_score_error"] for row in self.decode_rows) / len(self.decode_rows),
            "min_pearson": min(row["pearson"] for row in self.decode_rows),
            "min_spearman": min(row["spearman"] for row in self.decode_rows),
            "eviction_indices_exact_match": all(row["exact_match"] for row in self.decode_selection_rows),
        }

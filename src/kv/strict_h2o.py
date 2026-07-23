"""Paper-derived per-layer/per-KV-head H2O state candidate."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch

from src.kv.base_cache import KVCachePolicy
from src.kv.h2o_prefill_core import (
    H2O_PREFILL_MODES,
    PAPER_STYLE_FULL_PROMPT,
    select_heavy_recent_indices,
)


class StrictH2OIntegrationError(RuntimeError):
    """Raised when strict H2O state or runtime requirements are violated."""


@dataclass
class H2OHeadState:
    positions: List[int]
    scores: torch.Tensor


def gather_kv_by_head(
    key: torch.Tensor,
    value: torch.Tensor,
    indices: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gather distinct sequence indices for each physical KV head.

    key/value have shape [batch, kv_heads, sequence, head_dim].
    indices has shape [kv_heads, retained_length].
    """
    if key.shape != value.shape or key.dim() != 4:
        raise ValueError("key/value must have equal [batch, kv_heads, sequence, head_dim] shapes")
    if indices.dim() != 2 or int(indices.shape[0]) != int(key.shape[1]):
        raise ValueError("indices must have shape [kv_heads, retained_length]")
    if indices.numel() == 0:
        raise ValueError("strict H2O per-head gather requires non-empty indices")
    if indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("strict H2O gather indices must be integer tensors")
    if int(indices.min().item()) < 0 or int(indices.max().item()) >= int(key.shape[2]):
        raise ValueError("strict H2O gather index is outside the cache sequence")

    batch, kv_heads, _, head_dim = key.shape
    gather_index = indices.to(device=key.device, dtype=torch.long)
    gather_index = gather_index.unsqueeze(0).unsqueeze(-1).expand(batch, kv_heads, -1, head_dim)
    new_key = torch.gather(key, dim=2, index=gather_index)
    new_value = torch.gather(value, dim=2, index=gather_index.to(value.device))
    return new_key, new_value


class H2OStrictCandidate(KVCachePolicy):
    """Per-layer/per-KV-head cumulative H2O state machine."""

    method = "h2o_strict_candidate"
    requires_strict_runtime = True
    runtime_integration_ready = True
    paper_final_ready = False

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        kv_budget: int = 1024,
        heavy_budget: int | None = None,
        recent_budget: int | None = None,
        prefill_mode: str = PAPER_STYLE_FULL_PROMPT,
        **kwargs,
    ):
        self.num_layers = int(num_layers)
        self.num_kv_heads = int(num_kv_heads)
        kv_budget = int(kv_budget)
        if self.num_layers < 1 or self.num_kv_heads < 1:
            raise ValueError("strict H2O requires positive layer and KV-head counts")
        if kv_budget < 2:
            raise ValueError("strict H2O requires kv_budget >= 2")

        if heavy_budget is None and recent_budget is None:
            if kv_budget % 2:
                raise ValueError("paper-default strict H2O requires an even K+K KV budget")
            heavy_budget = recent_budget = kv_budget // 2
        elif heavy_budget is None or recent_budget is None:
            raise ValueError("set both heavy_budget and recent_budget, or neither")
        self.heavy_budget = int(heavy_budget)
        self.recent_budget = int(recent_budget)
        if self.heavy_budget < 0 or self.recent_budget < 0:
            raise ValueError("strict H2O requires non-negative heavy and recent budgets")
        if self.heavy_budget + self.recent_budget < 1:
            raise ValueError("strict H2O requires at least one retained cache slot")
        if self.heavy_budget + self.recent_budget != kv_budget:
            raise ValueError("heavy_budget + recent_budget must equal kv_budget")
        self.prefill_mode = str(prefill_mode)
        if self.prefill_mode not in H2O_PREFILL_MODES:
            raise ValueError(f"unsupported H2O prefill mode: {self.prefill_mode}")

        self._states: List[List[H2OHeadState]] = []
        self._last_step: Dict[str, object] = {}
        self._attention_updates = 0
        self._prefill_initialization_count = 0
        super().__init__(method=self.method, kv_budget=kv_budget, requires_attentions=False, **kwargs)

    def reset(self):
        super().reset()
        self._states = []
        self._last_step = {}
        self._attention_updates = 0
        self._prefill_initialization_count = 0

    @property
    def initialized(self) -> bool:
        return bool(self._states)

    @staticmethod
    def _validate_score_values(scores: torch.Tensor, context: str) -> None:
        if scores.numel() == 0:
            raise StrictH2OIntegrationError(f"{context}: attention scores are empty")
        if not torch.isfinite(scores).all():
            raise StrictH2OIntegrationError(f"{context}: attention scores are non-finite")
        if torch.any(scores < 0):
            raise StrictH2OIntegrationError(f"{context}: attention scores must be non-negative")
        if not torch.any(scores > 0):
            raise StrictH2OIntegrationError(f"{context}: attention scores are all zero")

    def _select_state(
        self,
        positions: Sequence[int],
        scores: torch.Tensor,
        *,
        context: str,
    ) -> Tuple[H2OHeadState, Dict[str, object]]:
        if len(positions) != int(scores.numel()):
            raise StrictH2OIntegrationError(f"{context}: position and score lengths differ")
        self._validate_score_values(scores, context)
        try:
            selection = select_heavy_recent_indices(
                positions,
                scores,
                heavy_count=self.heavy_budget,
                recent_count=self.recent_budget,
                context=context,
            )
        except RuntimeError as exc:
            raise StrictH2OIntegrationError(str(exc)) from exc
        keep_local = list(selection.keep_local_indices)
        kept_positions = [int(positions[idx]) for idx in keep_local]
        kept_scores = scores[torch.as_tensor(keep_local, dtype=torch.long, device=scores.device)]

        state = H2OHeadState(kept_positions, kept_scores.detach().float().clone())
        return state, {
            "heavy_positions": [int(positions[idx]) for idx in selection.heavy_local_indices],
            "recent_positions": [int(positions[idx]) for idx in selection.recent_local_indices],
            "evicted_positions": [int(positions[idx]) for idx in selection.evicted_local_indices],
            "tie_present": selection.tie_present,
        }

    def initialize_prefill(
        self,
        cumulative_scores: torch.Tensor,
        positions: Sequence[int] | None = None,
    ) -> None:
        """Initialize from reduced causal prefill scores.

        cumulative_scores must be [layers, kv_heads, sequence]. Producing this
        tensor exactly and memory-safely is a model-integration task; this state
        class intentionally does not accept square attention matrices.
        """
        if cumulative_scores.dim() != 3:
            raise StrictH2OIntegrationError(
                "strict H2O prefill expects reduced [layers, kv_heads, sequence] scores"
            )
        if tuple(cumulative_scores.shape[:2]) != (self.num_layers, self.num_kv_heads):
            raise StrictH2OIntegrationError("strict H2O prefill layer/KV-head shape mismatch")
        if self.initialized or self._prefill_initialization_count:
            raise StrictH2OIntegrationError("strict H2O initial prefill selection may execute only once")
        seq_len = int(cumulative_scores.shape[-1])
        logical_positions = list(range(seq_len)) if positions is None else [int(pos) for pos in positions]
        if len(logical_positions) != seq_len:
            raise StrictH2OIntegrationError("strict H2O prefill positions do not match score length")

        states: List[List[H2OHeadState]] = []
        diagnostics = []
        for layer in range(self.num_layers):
            layer_states = []
            for head in range(self.num_kv_heads):
                state, diag = self._select_state(
                    logical_positions,
                    cumulative_scores[layer, head].detach().float(),
                    context=f"prefill/layer={layer}/kv_head={head}",
                )
                layer_states.append(state)
                diagnostics.append({"layer": layer, "kv_head": head, **diag})
            states.append(layer_states)

        self._states = states
        self.original_seq_len = seq_len
        self.retained_kv_len = min(seq_len, int(self.kv_budget))
        self._prefill_initialization_count += 1
        self._last_step = {"phase": "prefill", "heads": diagnostics}

    def update_from_decode_scores(self, new_position: int, attention_scores: torch.Tensor) -> None:
        """Accumulate one reduced decode query and update each head's cache."""
        if not self.initialized:
            raise StrictH2OIntegrationError("strict H2O decode update called before prefill initialization")
        if attention_scores.dim() != 3:
            raise StrictH2OIntegrationError(
                "strict H2O decode expects reduced [layers, kv_heads, key_length] scores"
            )
        if tuple(attention_scores.shape[:2]) != (self.num_layers, self.num_kv_heads):
            raise StrictH2OIntegrationError("strict H2O decode layer/KV-head shape mismatch")

        new_position = int(new_position)
        max_position = max(pos for layer in self._states for state in layer for pos in state.positions)
        if new_position <= max_position:
            raise StrictH2OIntegrationError("strict H2O decode positions must be monotonic")

        next_states: List[List[H2OHeadState]] = []
        diagnostics = []
        for layer in range(self.num_layers):
            layer_states = []
            for head in range(self.num_kv_heads):
                old = self._states[layer][head]
                vector = attention_scores[layer, head].detach().float()
                expected = len(old.positions) + 1
                if int(vector.numel()) != expected:
                    raise StrictH2OIntegrationError(
                        f"decode/layer={layer}/kv_head={head}: expected {expected} scores, got {vector.numel()}"
                    )
                self._validate_score_values(vector, f"decode/layer={layer}/kv_head={head}")
                updated_scores = torch.cat((old.scores + vector[:-1], vector[-1:].clone()))
                candidate_positions = old.positions + [new_position]
                state, diag = self._select_state(
                    candidate_positions,
                    updated_scores,
                    context=f"decode/layer={layer}/kv_head={head}",
                )
                if len(candidate_positions) > self.kv_budget and len(diag["evicted_positions"]) != 1:
                    raise StrictH2OIntegrationError(
                        f"decode/layer={layer}/kv_head={head}: strict H2O must evict exactly one item"
                    )
                layer_states.append(state)
                diagnostics.append({"layer": layer, "kv_head": head, **diag})
            next_states.append(layer_states)

        self._states = next_states
        self.original_seq_len = max(self.original_seq_len + 1, new_position + 1)
        self.retained_kv_len = len(self._states[0][0].positions)
        self._attention_updates += 1
        self._last_step = {"phase": "decode", "new_position": new_position, "heads": diagnostics}

    def retained_indices(self) -> torch.Tensor:
        if not self.initialized:
            raise StrictH2OIntegrationError("strict H2O state is not initialized")
        lengths = {len(state.positions) for layer in self._states for state in layer}
        if len(lengths) != 1:
            raise StrictH2OIntegrationError("strict H2O cache lengths differ across layers or heads")
        return torch.tensor(
            [[state.positions for state in layer] for layer in self._states],
            dtype=torch.long,
        )

    def score_tensor(self) -> torch.Tensor:
        if not self.initialized:
            raise StrictH2OIntegrationError("strict H2O state is not initialized")
        return torch.stack([torch.stack([state.scores for state in layer]) for layer in self._states])

    def validate_state(self) -> Dict[str, object]:
        indices = self.retained_indices()
        scores = self.score_tensor()
        if int(indices.shape[-1]) > self.kv_budget:
            raise StrictH2OIntegrationError("strict H2O state exceeds the KV budget")
        if not torch.isfinite(scores).all() or not torch.any(scores > 0):
            raise StrictH2OIntegrationError("strict H2O accumulated scores are unavailable")
        for layer in range(self.num_layers):
            for head in range(self.num_kv_heads):
                positions = indices[layer, head].tolist()
                recent_count = min(self.recent_budget, len(positions))
                recent = sorted(positions)[-recent_count:] if recent_count else []
                if recent_count and positions[-recent_count:] != recent:
                    raise StrictH2OIntegrationError(
                        f"layer={layer}/kv_head={head}: recent region is not chronological"
                    )
        return {
            "status": "PASS",
            "layers": self.num_layers,
            "kv_heads": self.num_kv_heads,
            "retained_length": int(indices.shape[-1]),
            "budget_respected": int(indices.shape[-1]) <= self.kv_budget,
            "attention_scores_nonzero": bool(torch.any(scores > 0).item()),
            "layer_head_independent": True,
        }

    @staticmethod
    def assert_runtime_capabilities(
        *,
        reduced_attention_collector: bool,
        per_head_cache_gather: bool,
        monotonic_absolute_positions: bool,
        same_backend_fullkv_reference: bool,
        custom_generation_loop: bool,
    ) -> None:
        requirements = {
            "reduced_attention_collector": reduced_attention_collector,
            "per_head_cache_gather": per_head_cache_gather,
            "monotonic_absolute_positions": monotonic_absolute_positions,
            "same_backend_fullkv_reference": same_backend_fullkv_reference,
            "custom_generation_loop": custom_generation_loop,
        }
        missing = [name for name, available in requirements.items() if not available]
        if missing:
            raise StrictH2OIntegrationError(
                "strict H2O runtime is incomplete; missing: " + ", ".join(missing)
            )

    def _raise_unintegrated(self):
        raise StrictH2OIntegrationError(
            "h2o_strict_candidate requires model-level reduced attention collection, "
            "per-layer/per-KV-head cache gather, and a same-backend full-KV reference"
        )

    def compress_prefill(self, past_key_values, attentions=None, input_ids=None):
        self._raise_unintegrated()

    def update_decode(self, past_key_values, attentions=None, input_ids=None, step=None):
        self._raise_unintegrated()

    def stats(self) -> dict:
        out = super().stats()
        out.update({
            "method": self.method,
            "status": "candidate",
            "paper_final_ready": False,
            "runtime_integration_ready": True,
            "num_layers": self.num_layers,
            "num_kv_heads": self.num_kv_heads,
            "heavy_budget": self.heavy_budget,
            "recent_budget": self.recent_budget,
            "layer_head_independent_selection": True,
            "shared_keep_indices_across_layers": False,
            "attention_score_storage": "reduced_per_layer_per_kv_head_vectors",
            "attention_updates": self._attention_updates,
            "prefill_mode": self.prefill_mode,
            "prefill_initialization_count": self._prefill_initialization_count,
            "last_step": self._last_step,
        })
        return out

"""Synchronized cache state for the independent Qwen strict backend."""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from src.kv.strict_h2o import H2OStrictCandidate
from src.kv.h2o_prefill_core import (
    H2O_PREFILL_MODES,
    ONLINE_TOKENWISE_LEGACY,
    PAPER_STYLE_FULL_PROMPT,
    accumulate_prefill_query_row,
)
from src.kv.strict_streamingllm import StreamingLLMStrictCandidate


FULL_KV_STRICT_BACKEND = "full_kv_strict_backend"
STREAMINGLLM_STRICT_CANDIDATE = "streamingllm_strict_candidate"
H2O_STRICT_CANDIDATE = "h2o_strict_candidate"
STRICT_BACKEND_POLICIES = {
    FULL_KV_STRICT_BACKEND,
    STREAMINGLLM_STRICT_CANDIDATE,
    H2O_STRICT_CANDIDATE,
}


@dataclass
class StrictLayerCache:
    values: torch.Tensor
    logical_positions: torch.Tensor
    rotated_keys: Optional[torch.Tensor] = None
    pre_rope_keys: Optional[torch.Tensor] = None

    @property
    def sequence_length(self) -> int:
        return int(self.values.shape[-2])


@dataclass(frozen=True)
class AttentionKVView:
    key_states: torch.Tensor
    value_states: torch.Tensor
    key_is_pre_rope: bool
    rope_position_ids: Optional[torch.Tensor]


def gather_tensor_by_head(tensor: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    if tensor.dim() != 4:
        raise ValueError("per-head gather tensor must be [batch, heads, sequence, dim]")
    if indices.dim() != 2 or int(indices.shape[0]) != int(tensor.shape[1]):
        raise ValueError("per-head indices must be [heads, retained_length]")
    if indices.numel() == 0:
        raise ValueError("per-head gather indices cannot be empty")
    if int(indices.min().item()) < 0 or int(indices.max().item()) >= int(tensor.shape[2]):
        raise ValueError("per-head gather index is outside the sequence")
    index = indices.to(device=tensor.device, dtype=torch.long)
    index = index.unsqueeze(0).unsqueeze(-1).expand(tensor.shape[0], tensor.shape[1], -1, tensor.shape[3])
    return torch.gather(tensor, dim=2, index=index)


def synchronized_gather_by_head(
    key: torch.Tensor,
    value: torch.Tensor,
    score: torch.Tensor,
    positions: torch.Tensor,
    indices: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather K, V, score, and logical positions with identical head-wise indices."""
    if key.shape != value.shape:
        raise ValueError("K/V shape mismatch before synchronized gather")
    if score.dim() != 2 or positions.dim() != 2 or score.shape != positions.shape:
        raise ValueError("score/position metadata must have equal [heads, sequence] shapes")
    if tuple(score.shape) != (int(key.shape[1]), int(key.shape[2])):
        raise ValueError("score/position metadata does not align with K/V")
    gathered_key = gather_tensor_by_head(key, indices)
    gathered_value = gather_tensor_by_head(value, indices)
    meta_index = indices.to(device=score.device, dtype=torch.long)
    gathered_score = torch.gather(score, dim=1, index=meta_index)
    gathered_positions = torch.gather(positions, dim=1, index=meta_index.to(positions.device))
    return gathered_key, gathered_value, gathered_score, gathered_positions


def logical_positions_to_local_indices(
    current_positions: torch.Tensor,
    selected_positions: torch.Tensor,
) -> torch.Tensor:
    if current_positions.dim() != 2 or selected_positions.dim() != 2:
        raise ValueError("logical position tensors must be [heads, sequence]")
    if int(current_positions.shape[0]) != int(selected_positions.shape[0]):
        raise ValueError("logical position head counts differ")
    rows = []
    for head in range(int(current_positions.shape[0])):
        mapping = {int(pos): idx for idx, pos in enumerate(current_positions[head].tolist())}
        if len(mapping) != int(current_positions.shape[1]):
            raise RuntimeError(f"KV head {head} contains duplicate logical positions")
        try:
            rows.append([mapping[int(pos)] for pos in selected_positions[head].tolist()])
        except KeyError as exc:
            raise RuntimeError(f"selected logical position {exc.args[0]} is absent from KV head {head}") from exc
    return torch.tensor(rows, dtype=torch.long, device=current_positions.device)


class QwenStrictKVCache:
    """Batch-one tokenwise cache used only by the strict Qwen backend."""

    is_compileable = False

    def __init__(
        self,
        config,
        policy: str,
        *,
        kv_budget: int,
        sink_size: int = 4,
        heavy_budget: int | None = None,
        recent_budget: int | None = None,
        h2o_attention_capture=None,
        h2o_prefill_mode: str | None = None,
        allow_legacy_h2o_prefill: bool = False,
        diagnostic_mode: str | None = None,
        prompt_length: int | None = None,
        protected_positions: Sequence[int] | None = None,
        history_budget: int | None = None,
        record_retained_positions: bool = False,
    ):
        if policy not in STRICT_BACKEND_POLICIES:
            raise ValueError(f"unsupported strict backend policy: {policy}")
        self.policy = policy
        self.num_layers = int(config.num_hidden_layers)
        self.num_kv_heads = int(config.num_key_value_heads)
        self.kv_budget = int(kv_budget)
        allowed_diagnostic_modes = {None, "instruction_oracle", "decode_only", "prefill_only"}
        if diagnostic_mode not in allowed_diagnostic_modes:
            raise ValueError(f"unsupported strict-cache diagnostic mode: {diagnostic_mode}")
        if diagnostic_mode is not None and policy == FULL_KV_STRICT_BACKEND:
            raise ValueError("strict full does not accept a compression diagnostic mode")
        self.diagnostic_mode = diagnostic_mode
        self.prompt_length = None if prompt_length is None else int(prompt_length)
        self.h2o_prefill_mode = None
        if policy == H2O_STRICT_CANDIDATE:
            if h2o_prefill_mode is None:
                raise ValueError("H2O prefill mode must be explicit")
            self.h2o_prefill_mode = str(h2o_prefill_mode)
            if self.h2o_prefill_mode not in H2O_PREFILL_MODES:
                raise ValueError(f"unsupported H2O prefill mode: {self.h2o_prefill_mode}")
            if self.h2o_prefill_mode == PAPER_STYLE_FULL_PROMPT:
                if self.prompt_length is None or self.prompt_length < 1:
                    raise ValueError("paper-style H2O prefill requires the complete prompt length")
            elif not allow_legacy_h2o_prefill:
                raise RuntimeError(
                    "online_tokenwise_legacy requires explicit allow_legacy_h2o_prefill=True"
                )
        elif h2o_prefill_mode is not None or allow_legacy_h2o_prefill:
            raise ValueError("H2O prefill controls were supplied to a non-H2O policy")
        self.allow_legacy_h2o_prefill = bool(allow_legacy_h2o_prefill)
        if diagnostic_mode is not None and (self.prompt_length is None or self.prompt_length < 1):
            raise ValueError("diagnostic compression modes require a positive prompt length")
        self.protected_positions = frozenset(int(pos) for pos in (protected_positions or []))
        self.history_budget = int(history_budget if history_budget is not None else kv_budget)
        if self.history_budget < 1:
            raise ValueError("diagnostic history budget must be positive")
        if diagnostic_mode == "instruction_oracle":
            if not self.protected_positions:
                raise ValueError("instruction oracle requires protected prompt positions")
            if min(self.protected_positions) < 0 or max(self.protected_positions) >= self.prompt_length:
                raise ValueError("instruction-oracle protected position is outside the prompt")
        elif self.protected_positions:
            raise ValueError("protected positions are reserved for instruction-oracle diagnostics")
        self.record_retained_positions = bool(record_retained_positions)
        self.is_sliding = [False] * self.num_layers
        self.layers: List[Optional[StrictLayerCache]] = [None] * self.num_layers
        self.tokens_seen = 0
        self._active_step = False
        self._active_logical_position: Optional[int] = None
        self._active_rope_position: Optional[int] = None
        self._pre_step_length = 0
        self._processed_layers: List[int] = []
        self._pending_h2o_scores: Dict[int, torch.Tensor] = {}
        self._pending_score_summaries: Dict[int, dict] = {}
        self._paper_prefill_scores: List[Optional[torch.Tensor]] = [None] * self.num_layers
        self.h2o_prefill_complete = (
            policy != H2O_STRICT_CANDIDATE or self.h2o_prefill_mode == ONLINE_TOKENWISE_LEGACY
        )
        self.h2o_prefill_query_count = 0
        self.h2o_initial_selection_count = 0
        self.h2o_initial_pruning_count = 0
        self.h2o_prefill_peak_length = 0
        # Observation only. These counters do not influence score accumulation,
        # cache selection, or eviction decisions.
        self.h2o_timing = {
            "initial_cache_selection_seconds": 0.0,
            "decode_selection_cpu_seconds": 0.0,
        }
        self._h2o_initial_selection_on_active_step = False
        self._diagnostic_h2o_scores: List[Optional[torch.Tensor]] = [None] * self.num_layers
        self._diagnostic_h2o_last_step: Dict[str, object] = {}
        self._diagnostic_selected_positions: Optional[List[int]] = None
        self.h2o_attention_capture = h2o_attention_capture
        self.eviction_count = 0
        self.eviction_step_count = 0
        self.position_trace: List[dict] = []
        self.score_summary_history: List[dict] = []
        self.h2o_retention_events: List[dict] = []
        self.sink_checks = 0
        self.sink_passes = 0
        self.recent_checks = 0
        self.recent_passes = 0

        self.streaming_policy = None
        self.h2o_policy = None
        self._streaming_plan = None
        if policy == STREAMINGLLM_STRICT_CANDIDATE:
            self.streaming_policy = StreamingLLMStrictCandidate(
                kv_budget=self.kv_budget,
                sink_size=int(sink_size),
            )
        elif policy == H2O_STRICT_CANDIDATE:
            self.h2o_policy = H2OStrictCandidate(
                num_layers=self.num_layers,
                num_kv_heads=self.num_kv_heads,
                kv_budget=self.kv_budget,
                heavy_budget=heavy_budget,
                recent_budget=recent_budget,
                prefill_mode=self.h2o_prefill_mode,
            )

    def __len__(self) -> int:
        return self.num_layers

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if self._active_step:
            return self._pre_step_length
        layer = self.layers[layer_idx] if layer_idx < len(self.layers) else None
        return layer.sequence_length if layer is not None else 0

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        query_length = int(query_length)
        if query_length != 1:
            raise RuntimeError("strict backend requires tokenwise query_length=1")
        if not self._active_step:
            return self.get_seq_length(layer_idx) + query_length, 0
        length = self._pre_step_length + query_length
        if self.policy == STREAMINGLLM_STRICT_CANDIDATE and self._diagnostic_selected_positions is not None:
            length = len(self._diagnostic_selected_positions)
        elif self.policy == STREAMINGLLM_STRICT_CANDIDATE:
            length = min(length, self.kv_budget)
        return length, 0

    def update(self, *args, **kwargs):
        raise RuntimeError("QwenStrictKVCache.update must only be called through QwenStrictAttentionAdapter")

    def begin_step(self, logical_position: int) -> int:
        if self._active_step:
            raise RuntimeError("strict cache step already active")
        logical_position = int(logical_position)
        if self.policy == H2O_STRICT_CANDIDATE and self.h2o_prefill_mode == PAPER_STYLE_FULL_PROMPT:
            if logical_position >= int(self.prompt_length) and not self.h2o_prefill_complete:
                raise RuntimeError("decode cannot begin before paper-style H2O initial selection")
            if logical_position < int(self.prompt_length) and self.h2o_prefill_complete:
                raise RuntimeError("paper-style H2O initial selection occurred before prompt completion")
        if logical_position != self.tokens_seen:
            raise RuntimeError(
                f"strict cache requires contiguous logical positions: expected {self.tokens_seen}, got {logical_position}"
            )
        pre_step_length = self.get_seq_length(0)
        self._active_step = True
        self._active_logical_position = logical_position
        self._pre_step_length = pre_step_length
        self._processed_layers = []
        self._pending_h2o_scores = {}
        self._pending_score_summaries = {}
        self._h2o_initial_selection_on_active_step = False
        if self.policy == STREAMINGLLM_STRICT_CANDIDATE:
            self._diagnostic_selected_positions = self._streaming_positions_for_step(logical_position)
            if self._diagnostic_selected_positions is None:
                self._streaming_plan = self.streaming_policy.plan(logical_position + 1)
                self._active_rope_position = self._streaming_plan.retained_length - 1
            else:
                self._streaming_plan = None
                self._active_rope_position = len(self._diagnostic_selected_positions) - 1
        else:
            self._diagnostic_selected_positions = None
            self._active_rope_position = logical_position
        return int(self._active_rope_position)

    def _compression_active(self, logical_position: int) -> bool:
        if self.diagnostic_mode in {None, "instruction_oracle"}:
            return True
        if self.diagnostic_mode == "decode_only":
            return int(logical_position) >= int(self.prompt_length)
        if self.diagnostic_mode == "prefill_only":
            return int(logical_position) < int(self.prompt_length)
        raise RuntimeError(f"unknown diagnostic mode: {self.diagnostic_mode}")

    def _available_positions_with_current(self, logical_position: int) -> List[int]:
        layer = self.layers[0]
        if layer is None:
            return [int(logical_position)]
        existing = [int(pos) for pos in layer.logical_positions[0].tolist()]
        if int(logical_position) in existing:
            raise RuntimeError("diagnostic cache current logical position already exists")
        return existing + [int(logical_position)]

    def _streaming_positions_for_step(self, logical_position: int) -> Optional[List[int]]:
        if self.diagnostic_mode is None:
            return None
        available = self._available_positions_with_current(logical_position)
        if self.diagnostic_mode == "instruction_oracle":
            protected = [
                pos for pos in available
                if pos in self.protected_positions or pos >= int(self.prompt_length)
            ]
            protected_set = set(protected)
            compressible = [pos for pos in available if pos not in protected_set]
            selected = protected + compressible[-self.history_budget :]
            return sorted(set(selected))
        if not self._compression_active(logical_position):
            return available
        sink_count = min(self.streaming_policy.sink_size, len(available))
        sinks = available[:sink_count]
        recent = available[-self.streaming_policy.recent_size :]
        return sorted(set(sinks + recent))

    @staticmethod
    def _append_tensor(existing: Optional[torch.Tensor], current: torch.Tensor) -> torch.Tensor:
        if int(current.shape[-2]) != 1:
            raise RuntimeError("strict cache only accepts one current token per update")
        return current if existing is None else torch.cat((existing, current), dim=-2)

    def _new_position_column(self, device: torch.device) -> torch.Tensor:
        return torch.full(
            (self.num_kv_heads, 1),
            int(self._active_logical_position),
            dtype=torch.long,
            device=device,
        )

    def append_layer(
        self,
        layer_idx: int,
        *,
        pre_rope_key: torch.Tensor,
        rotated_key: torch.Tensor,
        value: torch.Tensor,
    ) -> AttentionKVView:
        if not self._active_step:
            raise RuntimeError("strict cache append called outside an active step")
        if layer_idx in self._processed_layers:
            raise RuntimeError(f"strict cache layer {layer_idx} updated twice in one step")
        if tuple(pre_rope_key.shape) != tuple(rotated_key.shape) or tuple(rotated_key.shape) != tuple(value.shape):
            raise RuntimeError("strict cache current K/V tensor shapes differ")
        if int(value.shape[0]) != 1 or int(value.shape[1]) != self.num_kv_heads:
            raise RuntimeError("strict cache currently supports batch=1 and configured physical KV heads")

        old = self.layers[layer_idx]
        old_positions = old.logical_positions if old is not None else None
        position_column = self._new_position_column(value.device)
        positions = position_column if old_positions is None else torch.cat((old_positions, position_column), dim=1)

        if self.policy == STREAMINGLLM_STRICT_CANDIDATE:
            existing_pre = old.pre_rope_keys if old is not None else None
            existing_values = old.values if old is not None else None
            pre_keys = self._append_tensor(existing_pre, pre_rope_key)
            values = self._append_tensor(existing_values, value)
            selected_positions = (
                self._diagnostic_selected_positions
                if self._diagnostic_selected_positions is not None
                else list(self._streaming_plan.source_indices)
            )
            selected = torch.tensor(
                selected_positions,
                dtype=torch.long,
                device=positions.device,
            ).unsqueeze(0).expand(self.num_kv_heads, -1)
            local_indices = logical_positions_to_local_indices(positions, selected)
            pre_keys = gather_tensor_by_head(pre_keys, local_indices)
            values = gather_tensor_by_head(values, local_indices)
            positions = torch.gather(positions, 1, local_indices)
            if not torch.equal(positions, selected):
                raise RuntimeError("StreamingLLM K/V gather and logical positions diverged")
            rope_positions = torch.arange(
                pre_keys.shape[-2], dtype=torch.long, device=pre_keys.device
            ).unsqueeze(0)
            self.layers[layer_idx] = StrictLayerCache(
                pre_rope_keys=pre_keys,
                rotated_keys=None,
                values=values,
                logical_positions=positions,
            )
            return AttentionKVView(pre_keys, values, True, rope_positions)

        existing_keys = old.rotated_keys if old is not None else None
        existing_values = old.values if old is not None else None
        keys = self._append_tensor(existing_keys, rotated_key)
        values = self._append_tensor(existing_values, value)
        self.layers[layer_idx] = StrictLayerCache(
            pre_rope_keys=None,
            rotated_keys=keys,
            values=values,
            logical_positions=positions,
        )
        return AttentionKVView(keys, values, False, None)

    def complete_layer(self, layer_idx: int) -> None:
        self._processed_layers.append(int(layer_idx))
        if self.policy != H2O_STRICT_CANDIDATE and layer_idx == self.num_layers - 1:
            self._finish_step()

    def capture_h2o_attention(
        self,
        *,
        layer_idx: int,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        scaling: float,
        scores: torch.Tensor,
    ) -> None:
        if self.policy != H2O_STRICT_CANDIDATE or self.h2o_attention_capture is None:
            return
        layer = self.layers[layer_idx]
        if layer is None:
            raise RuntimeError("H2O capture requires an initialized layer cache")
        self.h2o_attention_capture(
            logical_position=int(self._active_logical_position),
            layer_idx=int(layer_idx),
            query_states=query_states,
            key_states=key_states,
            attention_mask=attention_mask,
            scaling=float(scaling),
            candidate_scores=scores,
            logical_positions=layer.logical_positions,
        )

    def record_h2o_scores(self, layer_idx: int, scores: torch.Tensor, summary: dict) -> None:
        if self.policy != H2O_STRICT_CANDIDATE:
            raise RuntimeError("H2O scores were sent to a non-H2O cache")
        if scores.dim() != 3 or tuple(scores.shape[:2]) != (1, self.num_kv_heads):
            raise RuntimeError("H2O scores must be [1, kv_heads, key_length]")
        layer = self.layers[layer_idx]
        if layer is None or int(scores.shape[-1]) != layer.sequence_length:
            raise RuntimeError("H2O score length does not align with current K/V")
        self._pending_h2o_scores[layer_idx] = scores[0].detach().float()
        self._pending_score_summaries[layer_idx] = dict(summary)
        self._processed_layers.append(int(layer_idx))

        paper_prompt_step = (
            self.h2o_prefill_mode == PAPER_STYLE_FULL_PROMPT
            and int(self._active_logical_position) < int(self.prompt_length)
        )
        if paper_prompt_step:
            previous = self._paper_prefill_scores[layer_idx]
            accumulated = accumulate_prefill_query_row(
                None if previous is None else previous.unsqueeze(0),
                scores,
                context=f"prefill/layer={layer_idx}/query={self._active_logical_position}",
            )
            self._paper_prefill_scores[layer_idx] = accumulated[0]

        if layer_idx == self.num_layers - 1:
            if paper_prompt_step:
                self.h2o_prefill_query_count += 1
                self.h2o_prefill_peak_length = max(
                    self.h2o_prefill_peak_length,
                    int(self.layers[0].sequence_length),
                )
                if int(self._active_logical_position) == int(self.prompt_length) - 1:
                    self._finalize_paper_h2o_prefill()
            else:
                self._finalize_h2o_decode_or_legacy()
            self._record_h2o_score_summary()
            self._finish_step()

    @staticmethod
    def _diagnostic_rank(indices: Sequence[int], scores: torch.Tensor, count: int) -> List[int]:
        return sorted(indices, key=lambda index: (-float(scores[index].item()), int(index)))[: int(count)]

    def _diagnostic_h2o_selection(
        self,
        positions: torch.Tensor,
        scores: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[dict]]:
        if tuple(positions.shape) != tuple(scores.shape):
            raise RuntimeError("diagnostic H2O position/score metadata is not synchronized")
        selected_rows = []
        diagnostics = []
        for head in range(self.num_kv_heads):
            head_positions = [int(pos) for pos in positions[head].tolist()]
            head_scores = scores[head]
            if not torch.isfinite(head_scores).all() or not torch.any(head_scores > 0):
                raise RuntimeError("diagnostic H2O scores are non-finite or all zero")

            protected_local: List[int] = []
            candidate_local: List[int] = list(range(len(head_positions)))
            heavy_count = int(self.h2o_policy.heavy_budget)
            recent_count = int(self.h2o_policy.recent_budget)
            capacity = self.kv_budget
            if self.diagnostic_mode == "instruction_oracle":
                protected_local = [
                    index
                    for index, position in enumerate(head_positions)
                    if position in self.protected_positions or position >= int(self.prompt_length)
                ]
                protected_set = set(protected_local)
                candidate_local = [index for index in candidate_local if index not in protected_set]
                capacity = self.history_budget
                recent_count = max(1, capacity // 2)
                heavy_count = capacity - recent_count

            compression_active = self._compression_active(int(self._active_logical_position))
            if not compression_active or len(candidate_local) <= capacity:
                selected_local = list(range(len(head_positions)))
                heavy_local: List[int] = []
                recent_local = list(candidate_local)
            else:
                recent_local = sorted(
                    candidate_local,
                    key=lambda index: head_positions[index],
                    reverse=True,
                )[:recent_count]
                recent_set = set(recent_local)
                heavy_candidates = [index for index in candidate_local if index not in recent_set]
                if heavy_count:
                    candidate_scores = head_scores[
                        torch.as_tensor(heavy_candidates, dtype=torch.long, device=head_scores.device)
                    ]
                    if candidate_scores.numel() > 1 and float(candidate_scores.std(unbiased=False).item()) == 0.0:
                        raise RuntimeError("diagnostic H2O heavy-candidate scores are constant")
                    heavy_local = self._diagnostic_rank(heavy_candidates, head_scores, heavy_count)
                else:
                    heavy_local = []
                selected_local = sorted(set(protected_local + heavy_local + recent_local))

            selected_positions = [head_positions[index] for index in selected_local]
            expected_capacity = len(protected_local) + min(capacity, len(candidate_local))
            if self.diagnostic_mode == "instruction_oracle" and len(selected_local) != expected_capacity:
                raise RuntimeError("instruction-oracle H2O did not preserve protected plus bounded history tokens")
            if compression_active and self.diagnostic_mode != "instruction_oracle":
                if len(selected_local) > self.kv_budget:
                    raise RuntimeError("phase diagnostic H2O exceeds the strict KV budget")
            selected_rows.append(selected_local)
            diagnostics.append({
                "kv_head": head,
                "protected_positions": [head_positions[index] for index in protected_local],
                "heavy_positions": [head_positions[index] for index in heavy_local],
                "recent_positions": [head_positions[index] for index in recent_local],
                "selected_positions": selected_positions,
                "evicted_positions": sorted(set(head_positions) - set(selected_positions)),
            })
        lengths = {len(row) for row in selected_rows}
        if len(lengths) != 1:
            raise RuntimeError("diagnostic H2O selected different physical lengths across KV heads")
        return torch.tensor(selected_rows, dtype=torch.long, device=positions.device), diagnostics

    def _record_h2o_score_summary(self) -> None:
        if sorted(self._pending_score_summaries) != list(range(self.num_layers)):
            raise RuntimeError("H2O score summaries are incomplete")
        self.score_summary_history.append({
            "logical_position": int(self._active_logical_position),
            "layers": [self._pending_score_summaries[idx] for idx in range(self.num_layers)],
        })

    def _record_h2o_eviction_event(self, head_rows: Sequence[dict]) -> None:
        if not self.record_retained_positions:
            return
        event_heads = []
        for row in head_rows:
            evicted_positions = list(row.get("evicted_positions") or [])
            if evicted_positions:
                event_heads.append({
                    "layer": int(row["layer"]),
                    "kv_head": int(row["kv_head"]),
                    "evicted_positions": evicted_positions,
                })
        if event_heads:
            self.h2o_retention_events.append({
                "logical_position": int(self._active_logical_position),
                "phase": (
                    "initial_prefill_selection"
                    if self._h2o_initial_selection_on_active_step
                    else "decode_recurrent_selection"
                ),
                "heads": event_heads,
            })

    def _apply_policy_h2o_selection(
        self,
        *,
        selected_positions: torch.Tensor,
        preselection_scores: torch.Tensor,
        retained_scores: torch.Tensor,
        phase: str,
    ) -> int:
        if selected_positions.dim() != 3 or preselection_scores.dim() != 3:
            raise RuntimeError("H2O selected positions and scores must be [layer, kv_head, token]")
        if tuple(selected_positions.shape[:2]) != (self.num_layers, self.num_kv_heads):
            raise RuntimeError("H2O selection is not per-layer/per-KV-head")
        if tuple(retained_scores.shape) != tuple(selected_positions.shape):
            raise RuntimeError("retained H2O score state does not match selected positions")

        slot_evictions = 0
        for layer_idx in range(self.num_layers):
            layer = self.layers[layer_idx]
            if layer is None:
                raise RuntimeError("H2O selection encountered an uninitialized layer cache")
            current_positions = layer.logical_positions
            if tuple(preselection_scores[layer_idx].shape) != tuple(current_positions.shape):
                raise RuntimeError("H2O preselection score shape does not align with K/V positions")
            selected = selected_positions[layer_idx].to(current_positions.device)
            local_indices = logical_positions_to_local_indices(current_positions, selected)
            before_length = layer.sequence_length
            gathered_key, gathered_value, gathered_score, gathered_positions = synchronized_gather_by_head(
                layer.rotated_keys,
                layer.values,
                preselection_scores[layer_idx],
                current_positions,
                local_indices,
            )
            if not torch.equal(gathered_positions, selected):
                raise RuntimeError("H2O K/V and selected logical positions diverged")
            expected_scores = retained_scores[layer_idx].to(gathered_score.device)
            if not torch.equal(gathered_score, expected_scores):
                raise RuntimeError("H2O gathered score state diverged from selected score state")
            self.layers[layer_idx] = StrictLayerCache(
                pre_rope_keys=None,
                rotated_keys=gathered_key,
                values=gathered_value,
                logical_positions=gathered_positions,
            )
            removed_per_head = before_length - int(gathered_key.shape[-2])
            if removed_per_head < 0:
                raise RuntimeError("H2O selection increased the physical cache length")
            if phase == "decode" and removed_per_head not in (0, 1):
                raise RuntimeError("strict H2O decode must evict at most one token per layer/head")
            if phase == "initial_prefill":
                expected_removed = max(0, int(self.prompt_length) - self.kv_budget)
                if removed_per_head != expected_removed:
                    raise RuntimeError("paper-style H2O initial pruning occurred at the wrong boundary")
            slot_evictions += removed_per_head * self.num_kv_heads

        if slot_evictions:
            self.eviction_step_count += 1
            self.eviction_count += slot_evictions
            self._record_h2o_eviction_event(list((self.h2o_policy.stats().get("last_step") or {}).get("heads") or []))
        return slot_evictions

    def _initialize_diagnostic_paper_prefill(self, cumulative_scores: torch.Tensor) -> int:
        slot_evictions = 0
        layer_diagnostics = []
        for layer_idx in range(self.num_layers):
            layer = self.layers[layer_idx]
            local_indices, head_diagnostics = self._diagnostic_h2o_selection(
                layer.logical_positions,
                cumulative_scores[layer_idx],
            )
            before_length = layer.sequence_length
            gathered_key, gathered_value, gathered_score, gathered_positions = synchronized_gather_by_head(
                layer.rotated_keys,
                layer.values,
                cumulative_scores[layer_idx],
                layer.logical_positions,
                local_indices,
            )
            self.layers[layer_idx] = StrictLayerCache(
                pre_rope_keys=None,
                rotated_keys=gathered_key,
                values=gathered_value,
                logical_positions=gathered_positions,
            )
            self._diagnostic_h2o_scores[layer_idx] = gathered_score
            removed = before_length - int(gathered_key.shape[-2])
            if removed < 0:
                raise RuntimeError("diagnostic H2O initial gather increased cache length")
            slot_evictions += removed * self.num_kv_heads
            layer_diagnostics.append({"layer": layer_idx, "heads": head_diagnostics})

        flattened = [
            {"layer": layer_row["layer"], **head_row}
            for layer_row in layer_diagnostics
            for head_row in layer_row["heads"]
        ]
        if slot_evictions:
            self.eviction_step_count += 1
            self.eviction_count += slot_evictions
            self._record_h2o_eviction_event(flattened)
        self._diagnostic_h2o_last_step = {
            "logical_position": int(self._active_logical_position),
            "mode": self.diagnostic_mode,
            "phase": "initial_prefill_selection",
            "layers": layer_diagnostics,
        }
        return slot_evictions

    def _finalize_paper_h2o_prefill(self) -> None:
        if self.h2o_prefill_mode != PAPER_STYLE_FULL_PROMPT:
            raise RuntimeError("paper-style H2O prefill finalizer called in another mode")
        if int(self._active_logical_position) != int(self.prompt_length) - 1:
            raise RuntimeError("paper-style H2O initial selection ran before the full prompt")
        if self.h2o_prefill_complete or self.h2o_initial_selection_count:
            raise RuntimeError("paper-style H2O initial selection may execute only once")
        if any(scores is None for scores in self._paper_prefill_scores):
            raise RuntimeError("paper-style H2O did not accumulate every layer")
        cumulative_scores = torch.stack([scores for scores in self._paper_prefill_scores])
        expected_shape = (self.num_layers, self.num_kv_heads, int(self.prompt_length))
        if tuple(cumulative_scores.shape) != expected_shape:
            raise RuntimeError(
                f"paper-style H2O prompt score shape mismatch: {tuple(cumulative_scores.shape)} != {expected_shape}"
            )
        if not torch.isfinite(cumulative_scores).all() or not torch.any(cumulative_scores > 0):
            raise RuntimeError("paper-style H2O prompt scores are non-finite or all zero")

        # This is the sole initial selection boundary, so one synchronized
        # measurement is safe and avoids per-token timing synchronization.
        if cumulative_scores.is_cuda:
            torch.cuda.synchronize(cumulative_scores.device)
        selection_started = time.perf_counter()
        self._h2o_initial_selection_on_active_step = True
        if self.diagnostic_mode is None:
            self.h2o_policy.initialize_prefill(
                cumulative_scores,
                positions=list(range(int(self.prompt_length))),
            )
            slot_evictions = self._apply_policy_h2o_selection(
                selected_positions=self.h2o_policy.retained_indices(),
                preselection_scores=cumulative_scores,
                retained_scores=self.h2o_policy.score_tensor(),
                phase="initial_prefill",
            )
        else:
            slot_evictions = self._initialize_diagnostic_paper_prefill(cumulative_scores)
        self.h2o_initial_selection_count += 1
        if slot_evictions:
            self.h2o_initial_pruning_count += 1
        self.h2o_prefill_complete = True
        self._paper_prefill_scores = [None] * self.num_layers
        if cumulative_scores.is_cuda:
            torch.cuda.synchronize(cumulative_scores.device)
        self.h2o_timing["initial_cache_selection_seconds"] += time.perf_counter() - selection_started

    def _finalize_diagnostic_h2o(self) -> None:
        if sorted(self._pending_h2o_scores) != list(range(self.num_layers)):
            raise RuntimeError("diagnostic H2O did not collect scores for every layer")
        slot_evictions = 0
        layer_diagnostics = []
        for layer_idx in range(self.num_layers):
            layer = self.layers[layer_idx]
            current_scores = self._pending_h2o_scores[layer_idx]
            old_scores = self._diagnostic_h2o_scores[layer_idx]
            if old_scores is None:
                cumulative = current_scores.clone()
            else:
                if int(current_scores.shape[-1]) != int(old_scores.shape[-1]) + 1:
                    raise RuntimeError("diagnostic H2O current score vector is not aligned with prior state")
                cumulative = torch.cat(
                    (old_scores + current_scores[:, :-1], current_scores[:, -1:].clone()),
                    dim=1,
                )
            local_indices, head_diagnostics = self._diagnostic_h2o_selection(
                layer.logical_positions,
                cumulative,
            )
            before_length = layer.sequence_length
            gathered_key, gathered_value, gathered_score, gathered_positions = synchronized_gather_by_head(
                layer.rotated_keys,
                layer.values,
                cumulative,
                layer.logical_positions,
                local_indices,
            )
            self.layers[layer_idx] = StrictLayerCache(
                pre_rope_keys=None,
                rotated_keys=gathered_key,
                values=gathered_value,
                logical_positions=gathered_positions,
            )
            self._diagnostic_h2o_scores[layer_idx] = gathered_score
            removed = before_length - int(gathered_key.shape[-2])
            if removed < 0:
                raise RuntimeError("diagnostic H2O gather increased cache length")
            slot_evictions += removed * self.num_kv_heads
            layer_diagnostics.append({"layer": layer_idx, "heads": head_diagnostics})
        flattened = [
            {"layer": layer_row["layer"], **head_row}
            for layer_row in layer_diagnostics
            for head_row in layer_row["heads"]
        ]
        if slot_evictions:
            self.eviction_step_count += 1
            self.eviction_count += slot_evictions
            self._record_h2o_eviction_event(flattened)
        self._diagnostic_h2o_last_step = {
            "logical_position": int(self._active_logical_position),
            "mode": self.diagnostic_mode,
            "phase": "decode_or_legacy_online",
            "layers": layer_diagnostics,
        }

    def _finalize_h2o_decode_or_legacy(self) -> None:
        if self.h2o_prefill_mode == PAPER_STYLE_FULL_PROMPT and not self.h2o_prefill_complete:
            raise RuntimeError("paper-style H2O decode entered before initial selection")
        if self.diagnostic_mode is not None:
            self._finalize_diagnostic_h2o()
            return
        if sorted(self._pending_h2o_scores) != list(range(self.num_layers)):
            raise RuntimeError("H2O did not collect scores for every layer")
        selection_started = time.perf_counter()
        current_scores = torch.stack([self._pending_h2o_scores[idx] for idx in range(self.num_layers)])
        was_initialized = self.h2o_policy.initialized
        if was_initialized:
            old_scores = self.h2o_policy.score_tensor().to(current_scores.device)
            if int(current_scores.shape[-1]) != int(old_scores.shape[-1]) + 1:
                raise RuntimeError("H2O decode score vector is not aligned with retained prompt state")
            preselection_scores = torch.cat(
                (old_scores + current_scores[..., :-1], current_scores[..., -1:].clone()),
                dim=-1,
            )
            self.h2o_policy.update_from_decode_scores(int(self._active_logical_position), current_scores)
        else:
            if self.h2o_prefill_mode != ONLINE_TOKENWISE_LEGACY:
                raise RuntimeError("paper-style H2O score state is uninitialized at decode")
            preselection_scores = current_scores
            self.h2o_policy.initialize_prefill(
                current_scores,
                positions=[int(self._active_logical_position)],
            )

        self._apply_policy_h2o_selection(
            selected_positions=self.h2o_policy.retained_indices(),
            preselection_scores=preselection_scores,
            retained_scores=self.h2o_policy.score_tensor(),
            phase="decode" if was_initialized else "legacy_online_prefill",
        )
        # Decode selection is intentionally not synchronized per token. The
        # counter is CPU dispatch time; full decode time is measured by the
        # generation loop with CUDA synchronization at stage boundaries.
        self.h2o_timing["decode_selection_cpu_seconds"] += time.perf_counter() - selection_started

    def _finish_step(self) -> None:
        if sorted(self._processed_layers) != list(range(self.num_layers)):
            raise RuntimeError("strict cache step did not process every layer exactly once")
        self.validate()
        after_length = self.layers[0].sequence_length
        evicted = max(0, self._pre_step_length + 1 - after_length)
        if self.policy == STREAMINGLLM_STRICT_CANDIDATE and evicted:
            if self.diagnostic_mode is None and evicted != 1:
                raise RuntimeError("StreamingLLM must evict exactly one rolling token per overflow step")
            self.eviction_count += evicted
            self.eviction_step_count += 1

        if self.policy == STREAMINGLLM_STRICT_CANDIDATE and self.diagnostic_mode is None:
            retained = self.layers[0].logical_positions[0].tolist()
            sinks = list(range(min(self.streaming_policy.sink_size, self.tokens_seen + 1)))
            recent_count = min(self.streaming_policy.recent_size, self.tokens_seen + 1)
            recent = list(range(self.tokens_seen + 1 - recent_count, self.tokens_seen + 1))
            self.sink_checks += 1
            self.recent_checks += 1
            if set(sinks).issubset(retained):
                self.sink_passes += 1
            if set(recent).issubset(retained):
                self.recent_passes += 1

        if self.policy == STREAMINGLLM_STRICT_CANDIDATE:
            retained = self.layers[0].logical_positions[0].tolist()

        trace_row = {
            "logical_position": int(self._active_logical_position),
            "rope_position": int(self._active_rope_position),
            "physical_length_before": self._pre_step_length,
            "physical_length_after": after_length,
            "evicted": evicted,
        }
        if self.policy == STREAMINGLLM_STRICT_CANDIDATE:
            trace_row["retained_positions"] = list(retained)
            trace_row["position_metadata_synchronized"] = True
            if self.diagnostic_mode is None:
                trace_row["sink_positions"] = list(sinks)
                trace_row["recent_positions"] = list(recent)
        if self.policy == H2O_STRICT_CANDIDATE:
            trace_row.update({
                "h2o_prefill_mode": self.h2o_prefill_mode,
                "h2o_phase": (
                    "prefill"
                    if int(self._active_logical_position) < int(self.prompt_length or 0)
                    else "decode"
                ),
                "h2o_initial_selection": self._h2o_initial_selection_on_active_step,
                "h2o_prefill_complete": self.h2o_prefill_complete,
            })
            if self.record_retained_positions:
                trace_row["h2o_event_log_recorded"] = True
                trace_row["position_metadata_synchronized"] = True
        if self.diagnostic_mode is not None:
            trace_row.update({
                "diagnostic_mode": self.diagnostic_mode,
                "compression_active": self._compression_active(int(self._active_logical_position)),
            })
        self.position_trace.append(trace_row)
        self.tokens_seen += 1
        self._active_step = False
        self._active_logical_position = None
        self._active_rope_position = None
        self._processed_layers = []
        self._diagnostic_selected_positions = None

    def validate(self) -> None:
        initialized = [layer for layer in self.layers if layer is not None]
        if len(initialized) != self.num_layers:
            raise RuntimeError("strict cache is missing one or more layer states")
        lengths = {layer.sequence_length for layer in initialized}
        if len(lengths) != 1:
            raise RuntimeError(f"strict cache lengths differ across layers: {sorted(lengths)}")
        retained_length = next(iter(lengths))
        paper_prefill_in_progress = (
            self.policy == H2O_STRICT_CANDIDATE
            and self.h2o_prefill_mode == PAPER_STYLE_FULL_PROMPT
            and not self.h2o_prefill_complete
            and int(self._active_logical_position if self._active_logical_position is not None else -1)
            < int(self.prompt_length or 0)
        )
        if (
            self.policy != FULL_KV_STRICT_BACKEND
            and self.diagnostic_mode is None
            and retained_length > self.kv_budget
            and not paper_prefill_in_progress
        ):
            raise RuntimeError("strict compressed cache exceeds KV budget")
        for layer_idx, layer in enumerate(initialized):
            key = layer.pre_rope_keys if self.policy == STREAMINGLLM_STRICT_CANDIDATE else layer.rotated_keys
            if key is None or tuple(key.shape) != tuple(layer.values.shape):
                raise RuntimeError(f"layer {layer_idx} K/V shape mismatch")
            if tuple(layer.logical_positions.shape) != (self.num_kv_heads, retained_length):
                raise RuntimeError(f"layer {layer_idx} logical position metadata shape mismatch")
            for head in range(self.num_kv_heads):
                positions = layer.logical_positions[head].tolist()
                if len(set(positions)) != len(positions):
                    raise RuntimeError(f"layer {layer_idx} KV head {head} has duplicate logical positions")
        if self.policy == STREAMINGLLM_STRICT_CANDIDATE:
            if self.diagnostic_mode is None:
                expected = list(self._streaming_plan.source_indices)
            elif self._diagnostic_selected_positions is not None:
                expected = list(self._diagnostic_selected_positions)
            else:
                expected = initialized[0].logical_positions[0].tolist()
            for layer_idx, layer in enumerate(initialized):
                for head in range(self.num_kv_heads):
                    if layer.logical_positions[head].tolist() != expected:
                        raise RuntimeError(f"layer {layer_idx} KV head {head} violated the StreamingLLM plan")
        if (
            self.policy == H2O_STRICT_CANDIDATE
            and self.h2o_prefill_mode == PAPER_STYLE_FULL_PROMPT
            and self.h2o_prefill_complete
            and self.h2o_initial_selection_count != 1
        ):
            raise RuntimeError("paper-style H2O must complete exactly one initial selection")
        if self.policy == H2O_STRICT_CANDIDATE and self.diagnostic_mode is None and self.h2o_policy.initialized:
            expected = self.h2o_policy.retained_indices()
            for layer_idx, layer in enumerate(initialized):
                if not torch.equal(layer.logical_positions.cpu(), expected[layer_idx].cpu()):
                    raise RuntimeError(f"layer {layer_idx} cache positions diverged from H2O score state")

    def snapshot(self) -> dict:
        retained_length = self.get_seq_length(0)
        positions = []
        layer_shapes = []
        for layer in self.layers:
            positions.append(layer.logical_positions.tolist() if layer is not None else None)
            if layer is None:
                layer_shapes.append(None)
            else:
                key = layer.pre_rope_keys if self.policy == STREAMINGLLM_STRICT_CANDIDATE else layer.rotated_keys
                layer_shapes.append({"key": list(key.shape), "value": list(layer.values.shape)})
        sink_rate = self.sink_passes / self.sink_checks if self.sink_checks else None
        recent_rate = self.recent_passes / self.recent_checks if self.recent_checks else None
        return {
            "policy": self.policy,
            "tokens_seen": self.tokens_seen,
            "retained_length": retained_length,
            "kv_budget": self.kv_budget,
            "eviction_count": self.eviction_count,
            "eviction_step_count": self.eviction_step_count,
            "logical_positions": positions,
            "layer_shapes": layer_shapes,
            "position_trace": list(self.position_trace),
            "sink_retention_rate": sink_rate,
            "recent_retention_rate": recent_rate,
            "score_summary_history": list(self.score_summary_history),
            "h2o_retention_events": list(self.h2o_retention_events),
            "h2o_state": self.h2o_policy.stats() if self.h2o_policy is not None else None,
            "h2o_prefill": (
                {
                    "mode": self.h2o_prefill_mode,
                    "complete": self.h2o_prefill_complete,
                    "prompt_length": self.prompt_length,
                    "query_rows_accumulated": self.h2o_prefill_query_count,
                    "initial_selection_count": self.h2o_initial_selection_count,
                    "initial_pruning_count": self.h2o_initial_pruning_count,
                    "prefill_peak_cache_length": self.h2o_prefill_peak_length,
                    "legacy_opt_in": self.allow_legacy_h2o_prefill,
                    "fallback_used": False,
                    "timing": dict(self.h2o_timing),
                }
                if self.policy == H2O_STRICT_CANDIDATE
                else None
            ),
            "streaming_state": self.streaming_policy.stats() if self.streaming_policy is not None else None,
            "diagnostic": {
                "mode": self.diagnostic_mode,
                "prompt_length": self.prompt_length,
                "history_budget": self.history_budget,
                "protected_positions": sorted(self.protected_positions),
                "protected_position_count": len(self.protected_positions),
                "record_retained_positions": self.record_retained_positions,
                "h2o_last_step": self._diagnostic_h2o_last_step,
                "effective_cache_limit": (
                    len(self.protected_positions)
                    + self.history_budget
                    + max(
                        0,
                        self.tokens_seen - int(self.prompt_length or self.tokens_seen),
                    )
                    if self.diagnostic_mode == "instruction_oracle"
                    else self.kv_budget
                ),
            },
        }

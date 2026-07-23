"""Paper-derived StreamingLLM state planner.

This module is intentionally a strict candidate. It validates sink/recent
retention and cache-relative positions, but it does not patch Qwen attention to
store pre-RoPE keys or reapply RoPE. The ordinary HuggingFace cache path must not
run this candidate under a strict name.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

from src.kv.base_cache import KVCachePolicy


class StrictStreamingLLMIntegrationError(RuntimeError):
    """Raised when a runtime lacks a paper-required StreamingLLM capability."""


@dataclass(frozen=True)
class StreamingLLMCachePlan:
    """Retention and position plan for one logical sequence."""

    total_seen: int
    kv_budget: int
    sink_size: int
    recent_size: int
    source_indices: Tuple[int, ...]
    target_position_ids: Tuple[int, ...]
    next_query_position: int

    @property
    def retained_length(self) -> int:
        return len(self.source_indices)

    def to_dict(self) -> Dict[str, object]:
        return {
            "total_seen": self.total_seen,
            "kv_budget": self.kv_budget,
            "sink_size": self.sink_size,
            "recent_size": self.recent_size,
            "source_indices": list(self.source_indices),
            "target_position_ids": list(self.target_position_ids),
            "next_query_position": self.next_query_position,
            "retained_length": self.retained_length,
        }


class StreamingLLMStrictCandidate(KVCachePolicy):
    """Strict StreamingLLM planner without model-level RoPE integration."""

    method = "streamingllm_strict_candidate"
    requires_strict_runtime = True
    runtime_integration_ready = False
    paper_final_ready = False

    def __init__(self, kv_budget: int = 1024, sink_size: int = 4, **kwargs):
        kv_budget = int(kv_budget)
        sink_size = int(sink_size)
        if kv_budget < 2:
            raise ValueError("strict StreamingLLM requires kv_budget >= 2")
        if sink_size < 1:
            raise ValueError("strict StreamingLLM requires at least one attention sink")
        if sink_size >= kv_budget:
            raise ValueError("strict StreamingLLM requires room for at least one recent token")
        self.sink_size = sink_size
        self.recent_size = kv_budget - sink_size
        self.last_plan = None
        super().__init__(method=self.method, kv_budget=kv_budget, **kwargs)

    def reset(self):
        super().reset()
        self.last_plan = None

    def plan(self, total_seen: int) -> StreamingLLMCachePlan:
        """Plan source identities and cache-relative RoPE positions.

        total_seen counts logical tokens whose KV entries currently exist.
        Source indices are original token identities. Target positions are the
        contiguous positions that strict StreamingLLM must apply to cached keys.
        """
        total_seen = int(total_seen)
        if total_seen < 0:
            raise ValueError("total_seen must be non-negative")

        if total_seen <= self.kv_budget:
            source_indices = tuple(range(total_seen))
        else:
            sinks = tuple(range(self.sink_size))
            recent_start = total_seen - self.recent_size
            recent = tuple(range(recent_start, total_seen))
            source_indices = sinks + recent

        target_positions = tuple(range(len(source_indices)))
        plan = StreamingLLMCachePlan(
            total_seen=total_seen,
            kv_budget=int(self.kv_budget),
            sink_size=self.sink_size,
            recent_size=self.recent_size,
            source_indices=source_indices,
            target_position_ids=target_positions,
            next_query_position=len(source_indices),
        )
        self.validate_plan(plan)
        self.last_plan = plan
        self.original_seq_len = total_seen
        self.retained_kv_len = plan.retained_length
        self.keep_positions = list(plan.source_indices)
        self.position_ids = list(plan.target_position_ids)
        return plan

    def validate_plan(self, plan: StreamingLLMCachePlan) -> None:
        if plan.kv_budget != self.kv_budget:
            raise ValueError("plan budget does not match policy budget")
        if plan.retained_length > self.kv_budget:
            raise ValueError("strict StreamingLLM plan exceeds KV budget")
        if len(set(plan.source_indices)) != plan.retained_length:
            raise ValueError("strict StreamingLLM plan contains duplicate source indices")
        if tuple(sorted(plan.source_indices)) != plan.source_indices:
            raise ValueError("strict StreamingLLM source indices must be ordered")
        if plan.target_position_ids != tuple(range(plan.retained_length)):
            raise ValueError("strict StreamingLLM target positions must be cache-relative and contiguous")
        if plan.next_query_position != plan.retained_length:
            raise ValueError("strict StreamingLLM next query position must follow the active cache")

        expected_sinks = set(range(min(self.sink_size, plan.total_seen)))
        if not expected_sinks.issubset(plan.source_indices):
            raise ValueError("strict StreamingLLM plan dropped an attention sink")

        expected_recent_count = min(self.recent_size, plan.total_seen)
        expected_recent = set(range(plan.total_seen - expected_recent_count, plan.total_seen))
        if not expected_recent.issubset(plan.source_indices):
            raise ValueError("strict StreamingLLM plan dropped a recent token")

        if plan.total_seen <= self.kv_budget and plan.source_indices != tuple(range(plan.total_seen)):
            raise ValueError("below-budget strict StreamingLLM must retain the full cache")

    @staticmethod
    def assert_runtime_capabilities(
        *,
        pre_rope_key_cache: bool,
        rolling_rope_reapplication: bool,
        explicit_cache_relative_positions: bool,
        custom_generation_loop: bool,
    ) -> None:
        requirements = {
            "pre_rope_key_cache": pre_rope_key_cache,
            "rolling_rope_reapplication": rolling_rope_reapplication,
            "explicit_cache_relative_positions": explicit_cache_relative_positions,
            "custom_generation_loop": custom_generation_loop,
        }
        missing = [name for name, available in requirements.items() if not available]
        if missing:
            raise StrictStreamingLLMIntegrationError(
                "strict StreamingLLM runtime is incomplete; missing: " + ", ".join(missing)
            )

    def _raise_unintegrated(self):
        raise StrictStreamingLLMIntegrationError(
            "streamingllm_strict_candidate cannot run through post-RoPE HuggingFace KV pruning; "
            "implement pre-RoPE key storage and rolling RoPE reapplication first"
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
            "sink_size": self.sink_size,
            "recent_size": self.recent_size,
            "position_semantics": "cache_relative",
            "pre_rope_key_cache_required": True,
            "rolling_rope_reapplication_required": True,
            "runtime_integration_ready": False,
            "last_plan": self.last_plan.to_dict() if self.last_plan else None,
        })
        return out

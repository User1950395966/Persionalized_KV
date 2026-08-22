"""Non-executable interface contract for the future authorized B1 Q/K hook.

The protocol-freeze stage may validate metadata and tensor shapes, but it must
not load a model or execute a forward pass.  A later GPU implementation must
implement ``QKPrefillObserver`` additively and pass the frozen equivalence
checks before producing scientific diagnostics.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from src.kv_innovation.analysis.stage_c0_b import validate_gqa_mapping


@dataclass(frozen=True)
class QKObservationShape:
    batch_size: int
    prompt_token_count: int
    num_query_heads: int
    num_kv_heads: int
    head_dim: int
    layer: int


@dataclass(frozen=True)
class QKHookRequest:
    context_id: str
    prompt_sha256: str
    token_ids_sha256: str
    prompt_token_count: int
    representation_spaces: tuple[str, ...] = (
        "POST_ROPE_SHARED_GENERATION_BOUNDARY",
        "PRE_ROPE_POSITION_FREE",
    )
    page_size: int = 16


class QKPrefillObserver(Protocol):
    """Future observer API. Implementations must return ``None`` from hooks."""

    def begin_context(self, request: QKHookRequest) -> None: ...

    def observe_layer(self, shape: QKObservationShape, *, hidden_states, position_embeddings, attention_module) -> None: ...

    def finalize_context(self) -> dict: ...


def validate_qwen_observation_shape(shape: QKObservationShape, num_layers: int = 28) -> dict:
    if shape.batch_size != 1:
        raise ValueError("B1_PROTOCOL_REQUIRES_BATCH_SIZE_ONE")
    if shape.prompt_token_count <= 0:
        raise ValueError("EMPTY_PROMPT_OBSERVATION")
    if shape.layer < 0 or shape.layer >= num_layers:
        raise ValueError("LAYER_INDEX_OUT_OF_RANGE")
    mapping = validate_gqa_mapping(shape.num_query_heads, shape.num_kv_heads, shape.num_query_heads * shape.head_dim)
    if mapping["num_attention_heads"] != 28 or mapping["num_key_value_heads"] != 4 or mapping["head_dim"] != 128:
        raise ValueError("OBSERVED_QWEN_SHAPE_DIFFERS_FROM_FROZEN_ARCHITECTURE")
    return mapping

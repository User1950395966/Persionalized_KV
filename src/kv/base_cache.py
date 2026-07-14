"""Unified KV-cache compression policy interface.

All policies operate on HuggingFace causal LM past_key_values during inference.
They do not alter prompt construction or retrieve profile histories.
"""
from __future__ import annotations

from typing import List

import torch


SEQ_DIM = -2


def _layer_to_key_value(layer):
    if isinstance(layer, (tuple, list)) and len(layer) >= 2:
        return layer
    if hasattr(layer, "keys") and hasattr(layer, "values"):
        return (layer.keys, layer.values)
    if hasattr(layer, "key") and hasattr(layer, "value"):
        return (layer.key, layer.value)
    return None


def past_key_value_layers(past_key_values):
    if past_key_values is None:
        return None
    if hasattr(past_key_values, "to_legacy_cache"):
        return list(past_key_values.to_legacy_cache())
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        return list(zip(past_key_values.key_cache, past_key_values.value_cache))
    if hasattr(past_key_values, "layers"):
        layers = []
        for layer in past_key_values.layers:
            pair = _layer_to_key_value(layer)
            if pair is None:
                return None
            layers.append(pair)
        return layers
    try:
        layers = list(past_key_values)
    except TypeError:
        return None
    if not layers:
        return None
    out = []
    for layer in layers:
        pair = _layer_to_key_value(layer)
        if pair is None:
            return None
        out.append(pair)
    return out


class KVCachePolicy:
    def __init__(self, **kwargs):
        self.method = kwargs.get("method", self.__class__.__name__)
        self.kv_budget = kwargs.get("kv_budget")
        self.expected_num_layers = kwargs.get("expected_num_layers")
        self.requires_attentions = bool(kwargs.get("requires_attentions", False))
        self.reset()

    def reset(self):
        self.original_seq_len = 0
        self.retained_kv_len = 0
        self.keep_positions: List[int] = []
        self.position_ids: List[int] = []

    def compress_prefill(self, past_key_values, attentions=None, input_ids=None):
        self._init_positions_from_past(past_key_values)
        return past_key_values

    def update_decode(self, past_key_values, attentions=None, input_ids=None, step=None):
        self._append_latest_position(past_key_values)
        return past_key_values

    def stats(self) -> dict:
        ratio = self.retained_kv_len / self.original_seq_len if self.original_seq_len else 1.0
        return {
            "method": self.method,
            "kv_budget": self.kv_budget,
            "original_seq_len": self.original_seq_len,
            "retained_kv_len": self.retained_kv_len,
            "compression_ratio": ratio,
        }

    @staticmethod
    def kv_seq_len(past_key_values) -> int:
        if past_key_values is None:
            return 0
        layers = past_key_value_layers(past_key_values)
        if not layers:
            return 0
        key = layers[0][0]
        return int(key.shape[SEQ_DIM])

    def _validate_past(self, past_key_values, expected_seq_len=None, budget=None, context="") -> int:
        return validate_past_key_values(
            past_key_values,
            expected_seq_len=expected_seq_len,
            budget=budget,
            expected_num_layers=self.expected_num_layers,
            context=context,
        )

    def _init_positions_from_past(self, past_key_values) -> None:
        seq = self._validate_past(past_key_values, context="init_positions")
        self.original_seq_len = seq
        self.retained_kv_len = seq
        self.position_ids = list(range(seq))
        self.keep_positions = list(self.position_ids)

    def _append_latest_position(self, past_key_values) -> None:
        seq = self._validate_past(past_key_values, context="append_latest_position")
        if not self.position_ids:
            self._init_positions_from_past(past_key_values)
            return
        while len(self.position_ids) < seq:
            self.original_seq_len += 1
            self.position_ids.append(self.original_seq_len - 1)
        self.retained_kv_len = seq
        self.keep_positions = list(self.position_ids)


def validate_past_key_values(
    past_key_values,
    expected_seq_len: int | None = None,
    budget: int | None = None,
    expected_num_layers: int | None = None,
    context: str = "",
) -> int:
    """Validate HF past_key_values shape and optional sequence budget.

    The sequence dimension is fixed to -2 for GQA/MQA compatibility. Key and
    value tensors must be identical in shape; attention-head count may differ
    from KV-head count outside this function.
    """
    if past_key_values is None:
        raise RuntimeError(f"{context}: past_key_values is None")
    layers = past_key_value_layers(past_key_values)
    if not layers:
        raise RuntimeError(f"{context}: invalid past_key_values container")
    if expected_num_layers is not None and len(layers) != int(expected_num_layers):
        raise RuntimeError(
            f"{context}: expected {expected_num_layers} layers, got {len(layers)}"
        )

    seq_len = None
    for layer_idx, layer in enumerate(layers):
        if not isinstance(layer, (tuple, list)) or len(layer) < 2:
            raise RuntimeError(f"{context}: layer {layer_idx} does not contain key/value")
        k, v = layer[0], layer[1]
        if not hasattr(k, "shape") or not hasattr(v, "shape"):
            raise RuntimeError(f"{context}: layer {layer_idx} key/value are not tensors")
        if k.dim() < 3 or v.dim() < 3:
            raise RuntimeError(f"{context}: layer {layer_idx} key/value rank too small: {k.shape}, {v.shape}")
        if tuple(k.shape) != tuple(v.shape):
            raise RuntimeError(f"{context}: layer {layer_idx} key/value shape mismatch: {k.shape}, {v.shape}")
        cur = int(k.shape[SEQ_DIM])
        if seq_len is None:
            seq_len = cur
        elif cur != seq_len:
            raise RuntimeError(f"{context}: layer {layer_idx} seq_len={cur} differs from first layer seq_len={seq_len}")

    if expected_seq_len is not None and seq_len != int(expected_seq_len):
        raise RuntimeError(f"{context}: expected seq_len={expected_seq_len}, got {seq_len}")
    if budget is not None and seq_len > int(budget):
        raise RuntimeError(f"{context}: seq_len={seq_len} exceeds budget={budget}")
    return int(seq_len or 0)


def gather_past_by_indices(
    past_key_values,
    indices: List[int],
    budget: int | None = None,
    expected_num_layers: int | None = None,
):
    """Gather all layers' key/value cache along the sequence dimension.

    Key/value tensors use sequence dimension -2, e.g. [batch, kv_heads,
    seq_len, head_dim]. This supports GQA/MQA because KV head count may differ
    from attention head count, while the sequence dimension remains fixed.
    """
    if past_key_values is None:
        return None
    layers = past_key_value_layers(past_key_values)
    seq_len = validate_past_key_values(
        past_key_values,
        expected_num_layers=expected_num_layers,
        context="before_gather",
    )
    if not indices:
        validate_past_key_values(
            past_key_values,
            budget=budget,
            expected_num_layers=expected_num_layers,
            context="after_empty_gather",
        )
        return past_key_values
    if min(indices) < 0 or max(indices) >= seq_len:
        raise RuntimeError(f"before_gather: gather index out of range for seq_len={seq_len}: {indices}")

    new_layers = []
    for layer in layers:
        k, v = layer[0], layer[1]
        idx = torch.as_tensor(indices, dtype=torch.long, device=k.device)
        nk = torch.index_select(k, dim=SEQ_DIM, index=idx)
        nv = torch.index_select(v, dim=SEQ_DIM, index=idx.to(v.device))
        if len(layer) > 2:
            new_layers.append((nk, nv, *layer[2:]))
        else:
            new_layers.append((nk, nv))
    if hasattr(past_key_values, "layers") and not isinstance(past_key_values, (tuple, list)):
        try:
            gathered = type(past_key_values)(ddp_cache_data=new_layers)
        except Exception:
            from transformers.cache_utils import DynamicCache

            gathered = DynamicCache(ddp_cache_data=new_layers)
    else:
        gathered = tuple(new_layers)
    validate_past_key_values(
        gathered,
        expected_seq_len=len(indices),
        budget=budget,
        expected_num_layers=expected_num_layers,
        context="after_gather",
    )
    return gathered

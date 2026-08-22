"""Non-mutating Qwen2 prefill observer for the sealed C0-B v1.1 protocol."""
from __future__ import annotations

from collections import defaultdict
import math
from typing import Any

from src.kv_innovation.analysis.stage_c0_b import (
    ANCHOR_AGGREGATION_PRIMARY,
    ANCHOR_AGGREGATION_SENSITIVITY_A,
    ANCHOR_AGGREGATION_SENSITIVITY_B,
    QK_PRIMARY_SPACE,
    QK_SENSITIVITY_SPACE,
)
from src.kv_innovation.diagnostics.rope_v1_1 import apply_qwen_rope, relocate_anchor_q_post_rope


PAGE_SIZES = (16, 32, 64)
HEAD_DIM = 128
QUERY_HEADS = 28
KV_HEADS = 4
QUERY_HEADS_PER_KV = 7


def _base_bounds(keys, page_size: int = 16):
    import torch

    minimum, maximum = [], []
    for start in range(0, keys.shape[-2], page_size):
        page = keys[..., start:min(keys.shape[-2], start + page_size), :].float()
        minimum.append(torch.amin(page, dim=-2))
        maximum.append(torch.amax(page, dim=-2))
    return torch.stack(minimum, dim=-2), torch.stack(maximum, dim=-2)


def _regroup_bounds(key_min, key_max, factor: int):
    import torch

    mins, maxs = [], []
    for start in range(0, key_min.shape[-2], factor):
        mins.append(torch.amin(key_min[..., start:start + factor, :], dim=-2))
        maxs.append(torch.amax(key_max[..., start:start + factor, :], dim=-2))
    return torch.stack(mins, dim=-2), torch.stack(maxs, dim=-2)


def _token_page_bounds(query_tokens, key_min, key_max, chunk_size: int = 32):
    """Return [query_head, anchor_token, page] upper bounds in float32."""
    import torch

    if query_tokens.ndim != 3 or key_min.ndim != 2 or key_max.ndim != 2:
        raise RuntimeError("TOKEN_PAGE_BOUND_RANK_MISMATCH")
    if key_min.shape != key_max.shape or query_tokens.shape[-1] != key_min.shape[-1]:
        raise RuntimeError("TOKEN_PAGE_BOUND_DIMENSION_MISMATCH")
    chunks = []
    lo = key_min.float()[None, None, :, :]
    hi = key_max.float()[None, None, :, :]
    for start in range(0, query_tokens.shape[-2], chunk_size):
        query = query_tokens[:, start:start + chunk_size, :].float()[:, :, None, :]
        chunks.append(torch.maximum(query * lo, query * hi).sum(dim=-1))
    result = torch.cat(chunks, dim=1)
    if not torch.isfinite(result).all():
        raise RuntimeError("NONFINITE_RAW_CRITICALITY")
    return result


def _normalized_mass(raw):
    import torch

    scaled = raw.float() / math.sqrt(HEAD_DIM)
    mass = torch.softmax(scaled, dim=-1)
    if (
        not torch.isfinite(mass).all()
        or bool((mass < 0).any())
        or float(torch.max(torch.abs(mass.sum(dim=-1) - 1)).item()) > 1e-6
    ):
        raise RuntimeError("INVALID_NORMALIZED_CRITICALITY_MASS")
    return mass


class Qwen2QKObserverV11:
    """Observe one prompt prefill without mutating module inputs, outputs, or cache."""

    def __init__(self, *, model, context: dict, matched_contract: dict, pages_by_size: dict[int, list[dict]]):
        self.model = model
        self.context = context
        self.matched_contract = matched_contract
        self.pages_by_size = pages_by_size
        self.prompt_token_count = int(context["prompt_token_count"])
        self.anchor_indices = {
            name: [int(index) for index in indices]
            for name, indices in context["anchor_schema"]["anchor_token_indices"].items()
        }
        self.handles = []
        self.layer_count = 0
        self.position_semantics_status = None
        self.score_values: dict[tuple, list] = defaultdict(list)
        self.score_index: dict[tuple, dict] = {}
        self.key_values: dict[tuple, list] = defaultdict(list)
        self.key_index: dict[tuple, dict] = {}

    def install(self) -> None:
        if self.handles:
            raise RuntimeError("OBSERVER_ALREADY_INSTALLED")
        for layer_index, layer in enumerate(self.model.model.layers):
            handle = layer.self_attn.register_forward_pre_hook(
                self._make_hook(layer_index), with_kwargs=True,
            )
            self.handles.append(handle)

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def _make_hook(self, layer_index: int):
        def hook(module, args, kwargs):
            self._observe_layer(layer_index, module, args, kwargs)
            return None
        return hook

    def _observe_layer(self, layer_index: int, module, args, kwargs) -> None:
        import torch

        hidden_states = kwargs.get("hidden_states", args[0] if args else None)
        position_embeddings = kwargs.get("position_embeddings")
        if hidden_states is None or position_embeddings is None:
            raise RuntimeError("QWEN_HOOK_REQUIRED_ARGUMENT_MISSING")
        if hidden_states.shape[0] != 1 or hidden_states.shape[1] != self.prompt_token_count:
            raise RuntimeError("HOOK_INPUT_SHAPE_MISMATCH")
        cos_native, sin_native = position_embeddings
        position_ids = torch.arange(self.prompt_token_count, device=hidden_states.device).unsqueeze(0)
        if layer_index == 0:
            expected_cos, expected_sin = self.model.model.rotary_emb(hidden_states, position_ids)
            if not torch.equal(cos_native, expected_cos) or not torch.equal(sin_native, expected_sin):
                raise RuntimeError("NATIVE_PROMPT_POSITION_SEMANTICS_MISMATCH")
            self.position_semantics_status = "PASS"

        batch, sequence, _ = hidden_states.shape
        query_pre = module.q_proj(hidden_states).view(batch, sequence, QUERY_HEADS, HEAD_DIM).transpose(1, 2)
        key_pre = module.k_proj(hidden_states).view(batch, sequence, KV_HEADS, HEAD_DIM).transpose(1, 2)
        key_post = apply_qwen_rope(key_pre, cos_native.unsqueeze(1), sin_native.unsqueeze(1))
        boundary_ids = torch.full(
            (1, 1), self.prompt_token_count, dtype=position_ids.dtype, device=position_ids.device,
        )
        boundary_cos, boundary_sin = self.model.model.rotary_emb(hidden_states[:, :1, :], boundary_ids)
        query_post = relocate_anchor_q_post_rope(
            query_pre, boundary_cos.unsqueeze(1), boundary_sin.unsqueeze(1),
        )

        bounds = {}
        for space, keys in ((QK_SENSITIVITY_SPACE, key_pre), (QK_PRIMARY_SPACE, key_post)):
            base_min, base_max = _base_bounds(keys[0], 16)
            bounds[(space, 16)] = (base_min, base_max)
            bounds[(space, 32)] = _regroup_bounds(base_min, base_max, 2)
            bounds[(space, 64)] = _regroup_bounds(base_min, base_max, 4)
            for kind, tensor in (("min", base_min), ("max", base_max)):
                key = (space, kind)
                self.key_values[key].append(tensor.to(dtype=torch.float16, device="cpu").numpy())
                self.key_index[key] = {
                    "qk_representation_space": space, "bound_kind": kind, "page_size": 16,
                    "shape_per_layer": list(tensor.shape), "dtype": "float16",
                }

        matched_variants: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for pair in self.matched_contract["pairwise_matched_anchor_token_indices"]:
            if pair["comparison_status"] != "APPLICABLE":
                continue
            pair_id = f'{pair["anchor_a"]}__VS__{pair["anchor_b"]}'
            matched_variants[pair["anchor_a"]].append({
                "pair_id": pair_id, "side": "A", "indices": pair["left_token_indices"],
            })
            matched_variants[pair["anchor_b"]].append({
                "pair_id": pair_id, "side": "B", "indices": pair["right_token_indices"],
            })

        for space, queries in ((QK_SENSITIVITY_SPACE, query_pre[0]), (QK_PRIMARY_SPACE, query_post[0])):
            for page_size in PAGE_SIZES:
                key_min, key_max = bounds[(space, page_size)]
                for anchor_name, absolute_indices in self.anchor_indices.items():
                    relative_lookup = {absolute: offset for offset, absolute in enumerate(absolute_indices)}
                    anchor_query = queries[:, absolute_indices, :]
                    for kv_head in range(KV_HEADS):
                        q_start = kv_head * QUERY_HEADS_PER_KV
                        q_end = q_start + QUERY_HEADS_PER_KV
                        token_scores = _token_page_bounds(
                            anchor_query[q_start:q_end], key_min[kv_head], key_max[kv_head],
                        )
                        variants = [
                            (ANCHOR_AGGREGATION_PRIMARY, anchor_name, token_scores.amax(dim=1), None),
                            (ANCHOR_AGGREGATION_SENSITIVITY_A, anchor_name, token_scores.mean(dim=1), None),
                        ]
                        for matched in matched_variants.get(anchor_name, []):
                            relative = [relative_lookup[index] for index in matched["indices"]]
                            raw = token_scores[:, relative, :].amax(dim=1)
                            variant_name = f'{anchor_name}__MATCHED__{matched["pair_id"]}__{matched["side"]}'
                            variants.append((ANCHOR_AGGREGATION_SENSITIVITY_B, variant_name, raw, matched))
                        for aggregation, variant_name, raw_by_query_head, matched in variants:
                            mass_by_query_head = _normalized_mass(raw_by_query_head)
                            raw_group = raw_by_query_head.mean(dim=0)
                            mass_group = mass_by_query_head.mean(dim=0)
                            key = (space, page_size, aggregation, variant_name, kv_head)
                            self.score_values[(key, "raw")].append(raw_group.to("cpu", dtype=torch.float32).numpy())
                            self.score_values[(key, "mass")].append(mass_group.to("cpu", dtype=torch.float32).numpy())
                            self.score_index[key] = {
                                "qk_representation_space": space,
                                "page_size": page_size,
                                "anchor_aggregation": aggregation,
                                "anchor_variant": variant_name,
                                "base_anchor": anchor_name,
                                "kv_head": kv_head,
                                "mapped_query_heads": list(range(q_start, q_end)),
                                "matched_control": matched,
                                "raw_score_scale": "UNSCALED_U",
                                "mass_transform": "stable_float32_softmax(U/sqrt(128))_per_query_head_then_group_mean",
                            }
        self.layer_count += 1

    def finalize(self) -> tuple[dict[str, Any], dict[str, Any]]:
        import numpy as np

        if self.layer_count != 28 or self.position_semantics_status != "PASS":
            raise RuntimeError("INCOMPLETE_QK_OBSERVATION")
        arrays: dict[str, Any] = {}
        metadata = {
            "schema_version": "1.1", "layer_count": self.layer_count,
            "position_semantics_status": self.position_semantics_status,
            "key_bound_arrays": [], "criticality_arrays": [],
        }
        for ordinal, (key, values) in enumerate(sorted(self.key_values.items(), key=lambda item: str(item[0]))):
            name = f"key_bound_{ordinal:03d}"
            arrays[name] = np.stack(values, axis=0)
            metadata["key_bound_arrays"].append({"array_name": name, **self.key_index[key], "shape": list(arrays[name].shape)})
        grouped_score_keys = sorted({key for key, _kind in self.score_values}, key=str)
        for ordinal, key in enumerate(grouped_score_keys):
            raw_name = f"criticality_{ordinal:04d}_raw"
            mass_name = f"criticality_{ordinal:04d}_mass"
            arrays[raw_name] = np.stack(self.score_values[(key, "raw")], axis=0)
            arrays[mass_name] = np.stack(self.score_values[(key, "mass")], axis=0)
            if not np.isfinite(arrays[raw_name]).all() or not np.isfinite(arrays[mass_name]).all():
                raise RuntimeError("NONFINITE_FINAL_DIAGNOSTIC_ARRAY")
            metadata["criticality_arrays"].append({
                "raw_array_name": raw_name, "mass_array_name": mass_name,
                **self.score_index[key], "shape": list(arrays[raw_name].shape),
            })
        return arrays, metadata

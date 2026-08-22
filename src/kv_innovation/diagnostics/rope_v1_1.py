"""Exact tensor operations frozen by the Stage C0-B v1.1 amendment."""
from __future__ import annotations


def rotate_half(tensor):
    """Match transformers.models.qwen2.modeling_qwen2.rotate_half exactly."""
    import torch

    first = tensor[..., : tensor.shape[-1] // 2]
    second = tensor[..., tensor.shape[-1] // 2 :]
    return torch.cat((-second, first), dim=-1)


def apply_qwen_rope(tensor, cos, sin):
    """Apply Qwen RoPE without modifying model state or baseline attention code."""
    import torch

    if tensor.shape[-1] % 2:
        raise ValueError("ROPE_HEAD_DIM_MUST_BE_EVEN")
    first = tensor[..., : tensor.shape[-1] // 2]
    second = tensor[..., tensor.shape[-1] // 2 :]
    rotated = torch.cat((-second, first), dim=-1)
    return tensor * cos + rotated * sin


def relocate_anchor_q_post_rope(anchor_q_pre, boundary_cos, boundary_sin):
    """Relocate every anchor token Q to one shared first-decode position."""
    if boundary_cos.shape[-2] != 1 or boundary_sin.shape[-2] != 1:
        raise ValueError("SHARED_BOUNDARY_ROPE_MUST_HAVE_ONE_POSITION")
    return apply_qwen_rope(anchor_q_pre, boundary_cos, boundary_sin)

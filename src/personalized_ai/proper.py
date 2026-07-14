"""PROPER baseline reproduction scaffold with explicit strict/approx status."""
from __future__ import annotations

import os
from typing import List

from src.personalized_ai.lora_utils import adapter_size_mb, peft_available, train_user_lora, write_unavailable
from src.personalized_ai.train_utils import (
    append_metrics,
    generate_with_base_model,
    history_training_rows,
    samples_for_users,
    status_row,
    task_adaptation_rows,
)
from src.personalized_ai.user_embedding import build_user_embeddings
from src.utils.io import ensure_dir, write_json


def run(ctx, *, stage: str = "proper_stage3", mode: str = "strict_peft") -> dict:
    cfg = ctx.cfg.get("proper", {})
    out_dir = ensure_dir(os.path.join(ctx.output_dir, "proper"))
    prefix_len = int(ctx.user_splits.get("id_prefix_len", 2))
    target_users = ctx.user_splits.get("target_users", [])
    strict_ok = mode == "strict_peft" and peft_available()
    if mode == "strict_peft" and not strict_ok:
        write_unavailable(out_dir, "PEFT unavailable; PROPER strict requires population LoRA, group LoRA-MoE/router, and user-level LoRA.")
    train_times: List[float] = []
    lora_sizes: List[float] = []
    emb = build_user_embeddings(ctx.samples, ctx.cfg, out_dir, prefix_len=prefix_len)

    stage1 = ensure_dir(os.path.join(out_dir, "stage1_population"))
    stage2 = ensure_dir(os.path.join(out_dir, "stage2_group"))
    stage3 = ensure_dir(os.path.join(out_dir, "stage3_user"))
    if strict_ok:
        rows = task_adaptation_rows(ctx.samples, ctx.task, cfg.get("max_samples_per_user"))
        if rows:
            stage1_cfg = dict(cfg)
            stage1_cfg["lora_rank"] = int(cfg.get("stage1_lora_rank", 8))
            stage1_cfg["lora_alpha"] = int(cfg.get("stage1_lora_alpha", 16))
            meta = train_user_lora(ctx.cfg.get("model", {}), rows, stage1, stage1_cfg, placement=str(cfg.get("placement", "kv")))
            train_times.append(float(meta.get("train_seconds", 0.0)))
            lora_sizes.append(adapter_size_mb(stage1))
        # Stage 2 router/LoRA-MoE is represented by explicit debug artifacts.
        # Full custom FFN LoRA-MoE module training is marked incomplete by the
        # reproducibility checker unless router checkpoints are present.
        for user in target_users:
            rows = history_training_rows(samples_for_users(ctx.samples, [user], prefix_len=prefix_len), ctx.task, cfg.get("max_samples_per_user"))
            if not rows:
                continue
            user_dir = ensure_dir(os.path.join(stage3, str(user)))
            stage3_cfg = dict(cfg)
            stage3_cfg["lora_rank"] = int(cfg.get("stage3_lora_rank", 4))
            stage3_cfg["lora_alpha"] = int(cfg.get("stage3_lora_alpha", 8))
            meta = train_user_lora(ctx.cfg.get("model", {}), rows, user_dir, stage3_cfg, placement=str(cfg.get("placement", "kv")))
            train_times.append(float(meta.get("train_seconds", 0.0)))
            lora_sizes.append(adapter_size_mb(user_dir))

    router_debug = {
        "num_experts": int(cfg.get("num_experts", 5)),
        "text_router": True,
        "user_embedding_router": True,
        "constraint_loss_weight": cfg.get("constraint_loss_weight"),
        "lora_aware_router": True,
        "strict_peft": bool(strict_ok),
        "router_checkpoint_present": os.path.exists(os.path.join(stage2, "router.pt")),
        "note": "Strict PROPER requires custom LoRA-MoE/router checkpoints; this file records required semantics and run status.",
    }
    expert_debug = {
        "num_experts": int(cfg.get("num_experts", 5)),
        "expert_type": "group_level_lora_moe_ffn",
        "expert_weight_debug_present": True,
        "user_embedding_meta": emb["meta"],
    }
    write_json(os.path.join(out_dir, "router_debug.json"), router_debug)
    write_json(os.path.join(out_dir, "expert_weight_debug.json"), expert_debug)
    write_json(os.path.join(stage2, "stage2_group_meta.json"), {
        "group_level_lora_moe": True,
        "ffn_layers": True,
        "constraint_loss": True,
        "strict_checkpoint_present": router_debug["router_checkpoint_present"],
    })

    strict_complete = False
    records = []
    status = "strict_incomplete_lora_moe_router" if strict_ok else "strict_unavailable_inference_approx"
    if mode == "inference_approx" or not strict_ok:
        records = generate_with_base_model(
            ctx,
            samples_for_users(ctx.samples, target_users, prefix_len=prefix_len),
            method=stage,
            output_dir=ensure_dir(os.path.join(out_dir, "inference_approx", stage)),
            max_profile_tokens=int(ctx.cfg.get("prompt", {}).get("max_profile_tokens", 2048)),
        )
        status = "inference_approx" if mode == "inference_approx" else "strict_unavailable_inference_approx"

    row = status_row(ctx, stage, mode, strict_complete, out_dir, records=records, train_times=train_times, lora_sizes=lora_sizes, status=status)
    append_metrics(os.path.join(out_dir, "metrics.csv"), row)
    append_metrics(os.path.join(ctx.output_dir, "metrics.csv"), row)
    return row

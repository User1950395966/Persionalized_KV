"""MTA baseline reproduction scaffold with Meta-LoRA bank artifacts."""
from __future__ import annotations

import os
from typing import Dict, List

from src.personalized_ai.lora_utils import (
    adapter_size_mb,
    linear_merge_lora_state_dicts,
    peft_available,
    train_user_lora,
    write_unavailable,
)
from src.personalized_ai.train_utils import (
    append_metrics,
    generate_with_base_model,
    history_training_rows,
    samples_for_users,
    status_row,
)
from src.personalized_ai.user_embedding import build_user_embeddings, cosine, select_most_active_by_kmeans
from src.utils.io import ensure_dir, write_json


def _normalize_weights(vals: List[float]) -> List[float]:
    positives = [max(0.0, float(v)) for v in vals]
    total = sum(positives)
    if total <= 0:
        return [1.0 / len(vals) for _ in vals] if vals else []
    return [v / total for v in positives]


def run(ctx, *, mode: str = "strict_peft") -> dict:
    cfg = ctx.cfg.get("mta", {})
    out_dir = ensure_dir(os.path.join(ctx.output_dir, "mta"))
    prefix_len = int(ctx.user_splits.get("id_prefix_len", 2))
    target_users = ctx.user_splits.get("target_users", [])
    emb = build_user_embeddings(ctx.samples, ctx.cfg, out_dir, prefix_len=prefix_len)
    embeddings = emb["embeddings"]
    history_counts = ctx.user_splits.get("history_item_counts", {})
    candidates = [u for u in embeddings if u not in set(target_users)]
    anchors = select_most_active_by_kmeans(embeddings={u: embeddings[u] for u in candidates}, history_counts=history_counts, k=int(cfg.get("bank_size", 50)))
    write_json(os.path.join(out_dir, "anchor_users.json"), {
        "anchor_users": anchors,
        "anchor_selection": cfg.get("anchor_selection", "kmeans_most_active"),
        "bank_size": len(anchors),
    })

    strict_ok = mode == "strict_peft" and peft_available()
    train_times: List[float] = []
    lora_sizes: List[float] = []
    bank_root = ensure_dir(os.path.join(out_dir, "anchor_lora_bank"))
    anchor_dirs: Dict[str, str] = {}
    if mode == "strict_peft" and not strict_ok:
        write_unavailable(out_dir, "PEFT unavailable; MTA strict requires anchor LoRA bank, weighted merge, and residual LoRA training.")
    if strict_ok:
        for user in anchors:
            rows = history_training_rows(samples_for_users(ctx.samples, [user], prefix_len=prefix_len), ctx.task, cfg.get("max_samples_per_user"))
            if not rows:
                continue
            user_dir = ensure_dir(os.path.join(bank_root, str(user)))
            meta = train_user_lora(ctx.cfg.get("model", {}), rows, user_dir, cfg, placement=str(cfg.get("placement", "kv")))
            train_times.append(float(meta.get("train_seconds", 0.0)))
            lora_sizes.append(adapter_size_mb(user_dir))
            anchor_dirs[user] = user_dir

    top_k = int(cfg.get("top_k_anchors", 2))
    merge_debug: Dict[str, dict] = {}
    residual_root = ensure_dir(os.path.join(out_dir, "residual_loras"))
    for user in target_users:
        sims = [(a, cosine(embeddings.get(user, []), embeddings.get(a, []))) for a in anchors]
        sims = sorted(sims, key=lambda x: x[1], reverse=True)[:top_k]
        alphas = _normalize_weights([s for _, s in sims])
        top_users = [a for a, _ in sims]
        merge_dir = ensure_dir(os.path.join(out_dir, "merged_loras", str(user)))
        merge_meta = linear_merge_lora_state_dicts([anchor_dirs[a] for a in top_users if a in anchor_dirs], alphas[: len([a for a in top_users if a in anchor_dirs])], merge_dir)
        residual_meta = {"status": "not_run", "rank": int(cfg.get("residual_lora_rank", 4))}
        if strict_ok:
            rows = history_training_rows(samples_for_users(ctx.samples, [user], prefix_len=prefix_len), ctx.task, cfg.get("max_samples_per_user"))
            if rows:
                residual_cfg = dict(cfg)
                residual_cfg["lora_rank"] = int(cfg.get("residual_lora_rank", 4))
                residual_cfg["lora_alpha"] = int(cfg.get("residual_lora_alpha", 8))
                user_res_dir = ensure_dir(os.path.join(residual_root, str(user)))
                residual_meta = train_user_lora(ctx.cfg.get("model", {}), rows, user_res_dir, residual_cfg, placement=str(cfg.get("placement", "kv")))
                train_times.append(float(residual_meta.get("train_seconds", 0.0)))
                lora_sizes.append(adapter_size_mb(user_res_dir))
        merge_debug[str(user)] = {
            "target_user": user,
            "top_k_anchor_users": top_users,
            "cosine_similarities": [s for _, s in sims],
            "normalized_alpha_weights": alphas,
            "merge_meta": merge_meta,
            "residual_lora_train_loss": residual_meta.get("final_loss"),
            "residual_lora_meta": residual_meta,
        }
    write_json(os.path.join(out_dir, "merge_coefficients.json"), merge_debug)

    strict_complete = False
    records = []
    status = "strict_incomplete_weighted_merge_or_residual_stack" if strict_ok else "strict_unavailable_inference_approx"
    if mode == "inference_approx" or not strict_ok:
        records = generate_with_base_model(
            ctx,
            samples_for_users(ctx.samples, target_users, prefix_len=prefix_len),
            method="mta",
            output_dir=ensure_dir(os.path.join(out_dir, "inference_approx")),
            max_profile_tokens=int(ctx.cfg.get("prompt", {}).get("max_profile_tokens", 2048)),
        )
        status = "inference_approx" if mode == "inference_approx" else "strict_unavailable_inference_approx"

    row = status_row(ctx, "mta", mode, strict_complete, out_dir, records=records, train_times=train_times, lora_sizes=lora_sizes, status=status)
    append_metrics(os.path.join(out_dir, "metrics.csv"), row)
    append_metrics(os.path.join(ctx.output_dir, "metrics.csv"), row)
    return row

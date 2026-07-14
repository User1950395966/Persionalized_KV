"""PER-PCS baseline reproduction scaffold with strict PEFT artifact checks."""
from __future__ import annotations

import os
from typing import Dict, List

from src.personalized_ai.lora_utils import adapter_size_mb, peft_available, train_user_lora, write_unavailable
from src.personalized_ai.train_utils import (
    append_metrics,
    generate_with_base_model,
    history_training_rows,
    samples_for_users,
    status_row,
    task_adaptation_rows,
)
from src.personalized_ai.user_embedding import build_user_embeddings, select_most_active_by_kmeans
from src.utils.io import ensure_dir, write_json


def run(ctx, *, mode: str = "strict_peft") -> dict:
    cfg = ctx.cfg.get("per_pcs", {})
    out_dir = ensure_dir(os.path.join(ctx.output_dir, "per_pcs"))
    prefix_len = int(ctx.user_splits.get("id_prefix_len", 2))
    target_users = ctx.user_splits.get("target_users", [])
    excluded = set(target_users) | set(ctx.user_splits.get("sharer_users", []))
    candidate_samples = [s for s in ctx.samples if (s.get("personalized_user_id") not in excluded)]
    emb = build_user_embeddings(ctx.samples, ctx.cfg, out_dir, prefix_len=prefix_len)
    history_counts = ctx.user_splits.get("history_item_counts", {})
    candidate_users = [u for u in emb["embeddings"] if u not in set(target_users)]
    selected = select_most_active_by_kmeans(
        {u: emb["embeddings"][u] for u in candidate_users},
        history_counts,
        int(cfg.get("num_sharers", ctx.cfg.get("splits", {}).get("max_sharer_users", 50))),
    )
    write_json(os.path.join(out_dir, "sharers.json"), {
        "selected_sharer_ids": selected,
        "selection": "history_cluster_kmeans_most_active",
        "num_sharers": len(selected),
    })

    strict_ok = mode == "strict_peft" and peft_available()
    train_times: List[float] = []
    lora_sizes: List[float] = []
    piece_pool: List[dict] = []
    if mode == "strict_peft" and not strict_ok:
        write_unavailable(out_dir, "PEFT unavailable; PER-PCS strict requires task adaptation, sharer PEFT training, and gate training.")
    if strict_ok:
        task_dir = ensure_dir(os.path.join(out_dir, "base_task_adaptation"))
        task_rows = task_adaptation_rows(candidate_samples, ctx.task, cfg.get("max_samples_per_user"))
        if task_rows:
            meta = train_user_lora(
                ctx.cfg.get("model", {}),
                task_rows,
                task_dir,
                cfg.get("task_lora", cfg),
                placement=str(cfg.get("placement", "kv")),
                max_seq_length=int(cfg.get("max_seq_length", 768)),
            )
            train_times.append(float(meta.get("train_seconds", 0.0)))
            lora_sizes.append(adapter_size_mb(task_dir))
        sharer_root = ensure_dir(os.path.join(out_dir, "sharer_loras"))
        for user in selected:
            rows = history_training_rows(samples_for_users(ctx.samples, [user], prefix_len=prefix_len), ctx.task, cfg.get("max_samples_per_user"))
            if not rows:
                continue
            user_dir = ensure_dir(os.path.join(sharer_root, str(user)))
            meta = train_user_lora(ctx.cfg.get("model", {}), rows, user_dir, cfg, placement=str(cfg.get("placement", "kv")))
            train_times.append(float(meta.get("train_seconds", 0.0)))
            lora_sizes.append(adapter_size_mb(user_dir))
            piece_pool.append({"sharer_user": user, "adapter_dir": user_dir, "piece_type": "lora_layer_update"})

    gate_steps = int(cfg.get("gate_steps", 50))
    strict_complete = False
    gate_meta = {
        "gate_training_present": False,
        "gate_steps": gate_steps,
        "frozen_lora_parameters": True,
        "status": "not_implemented_custom_gate_training",
        "reason": "Sharer LoRA artifacts can be trained, but the post-hoc frozen-LoRA gate optimizer is not completed in this scaffold.",
    }
    write_json(os.path.join(out_dir, "gate_training_meta.json"), gate_meta)
    write_json(os.path.join(out_dir, "piece_pool_meta.json"), {
        "pieces": piece_pool,
        "num_pieces": len(piece_pool),
        "piece_definition": "each sharer LoRA layer low-rank update is treated as one piece",
        "base_task_adaptation": os.path.join(out_dir, "base_task_adaptation"),
    })
    selection_debug: Dict[str, dict] = {}
    for user in target_users:
        selection_debug[str(user)] = {
            "selected_sharer_ids": selected[: int(cfg.get("top_k_pieces", 2))],
            "selected_piece_ids_per_layer": {},
            "piece_weights": [],
            "whether_training_free_assembly": True,
            "status": "metadata_only" if not strict_complete else "assembly_ready",
        }
    assembly_dir = ensure_dir(os.path.join(out_dir, "target_assembled_peft"))
    write_json(os.path.join(out_dir, "piece_selection_debug.json"), selection_debug)
    write_json(os.path.join(assembly_dir, "assembly_meta.json"), {
        "training_free_assembly": True,
        "top_k_pieces": cfg.get("top_k_pieces", "task_specific"),
        "share_ratio": cfg.get("share_ratio", 1.0),
        "strict_peft": bool(strict_complete),
    })

    records = []
    status = "strict_incomplete_gate_training" if strict_ok else "strict_unavailable_inference_approx"
    if mode == "inference_approx" or not strict_ok:
        records = generate_with_base_model(
            ctx,
            samples_for_users(ctx.samples, target_users, prefix_len=prefix_len),
            method="per_pcs",
            output_dir=ensure_dir(os.path.join(out_dir, "inference_approx")),
            max_profile_tokens=int(ctx.cfg.get("prompt", {}).get("max_profile_tokens", 2048)),
        )
        status = "inference_approx" if mode == "inference_approx" else "strict_unavailable_inference_approx"

    row = status_row(ctx, "per_pcs", mode, strict_complete, out_dir, records=records, train_times=train_times, lora_sizes=lora_sizes, status=status)
    append_metrics(os.path.join(out_dir, "metrics.csv"), row)
    append_metrics(os.path.join(ctx.output_dir, "metrics.csv"), row)
    return row

"""OPPU baseline: one PEFT/LoRA adapter per target user."""
from __future__ import annotations

import os
import time
from typing import List

from src.personalized_ai.lora_utils import adapter_size_mb, generate_with_user_adapters, peft_available, train_user_lora, write_unavailable
from src.personalized_ai.train_utils import (
    append_metrics,
    generate_with_base_model,
    history_training_rows,
    samples_for_users,
    save_predictions,
    status_row,
)
from src.utils.io import ensure_dir, write_json, write_jsonl


def run(ctx, *, placement: str = "kv", mode: str = "strict_peft") -> dict:
    cfg = ctx.cfg.get("oppu", {})
    method = f"oppu_{placement}"
    out_dir = ensure_dir(os.path.join(ctx.output_dir, "oppu", method))
    lora_root = ensure_dir(os.path.join(out_dir, "user_loras"))
    target_users = ctx.user_splits.get("target_users", [])
    prefix_len = int(ctx.user_splits.get("id_prefix_len", 2))
    max_samples_per_user = cfg.get("max_samples_per_user", ctx.cfg.get("data", {}).get("max_samples_per_user"))
    train_logs: List[dict] = []
    train_times: List[float] = []
    lora_sizes: List[float] = []
    strict_ok = mode == "strict_peft" and peft_available()

    if mode == "strict_peft" and not strict_ok:
        write_unavailable(out_dir, "PEFT/torch/transformers unavailable; OPPU strict requires one LoRA training run per target user.")
    adapter_by_user = {}
    if strict_ok:
        for user in target_users:
            user_samples = samples_for_users(ctx.samples, [user], prefix_len=prefix_len)
            rows = history_training_rows(user_samples, ctx.task, max_samples_per_user=max_samples_per_user)
            if not rows:
                train_logs.append({"user_id": user, "status": "skipped", "reason": "no history training rows"})
                continue
            user_dir = ensure_dir(os.path.join(lora_root, str(user)))
            t0 = time.time()
            try:
                meta = train_user_lora(
                    ctx.cfg.get("model", {}),
                    rows,
                    user_dir,
                    cfg,
                    placement=placement,
                    max_seq_length=int(cfg.get("max_seq_length", 768)),
                )
                elapsed = float(meta.get("train_seconds", time.time() - t0))
                train_times.append(elapsed)
                lora_sizes.append(adapter_size_mb(user_dir))
                train_logs.append({"user_id": user, "status": "trained", **meta})
                adapter_by_user[str(user)] = user_dir
            except Exception as exc:
                train_logs.append({"user_id": user, "status": "failed", "reason": str(exc)})
        write_jsonl(os.path.join(out_dir, "train_log.jsonl"), train_logs)

    eval_samples = samples_for_users(ctx.samples, target_users, prefix_len=prefix_len)
    records = []
    strict_complete = bool(strict_ok and adapter_by_user and set(map(str, target_users)).issubset(set(adapter_by_user)))
    if strict_complete:
        try:
            records = generate_with_user_adapters(
                ctx.cfg.get("model", {}),
                adapter_by_user,
                eval_samples,
                ctx.task,
                ctx.task_kind,
                ensure_dir(os.path.join(out_dir, "strict_predictions")),
                max_profile_tokens=int(ctx.cfg.get("prompt", {}).get("max_profile_tokens", 2048)),
            )
            status = "strict_peft"
        except Exception as exc:
            records = []
            save_predictions(out_dir, records)
            status = f"strict_adapter_inference_failed: {exc}"
            strict_complete = False
    elif mode == "inference_approx" or not strict_ok:
        approx_dir = ensure_dir(os.path.join(out_dir, "inference_approx"))
        records = generate_with_base_model(
            ctx,
            eval_samples,
            method=method,
            output_dir=approx_dir,
            max_profile_tokens=int(ctx.cfg.get("prompt", {}).get("max_profile_tokens", 2048)),
        )
        status = "inference_approx" if mode == "inference_approx" else "strict_unavailable_inference_approx"
    else:
        save_predictions(out_dir, records)
        status = "strict_incomplete_missing_user_loras"

    write_json(os.path.join(out_dir, "oppu_meta.json"), {
        "method": method,
        "mode": mode,
        "strict_peft": bool(strict_complete),
        "placement": placement,
        "target_users": target_users,
        "one_lora_per_target_user": True,
        "user_lora_dir": lora_root,
        "train_log": os.path.join(out_dir, "train_log.jsonl"),
        "status": status,
    })
    row = status_row(
        ctx,
        method,
        mode,
        strict_complete,
        out_dir,
        placement=placement,
        records=records,
        train_times=train_times,
        lora_sizes=lora_sizes,
        status=status,
    )
    append_metrics(os.path.join(out_dir, "metrics.csv"), row)
    append_metrics(os.path.join(ctx.output_dir, "metrics.csv"), row)
    return row

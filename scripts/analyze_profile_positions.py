"""Profile position statistics for LaMP analysis experiments."""
from __future__ import annotations

from statistics import mean
from typing import Dict, List

from src.data.lamp_loader import build_prompt, load_lamp_samples, normalize_task


def _profile_text(prompt: str) -> str:
    start = prompt.find("[User History]")
    end = prompt.find("[Current Input]")
    if start < 0 or end < 0 or end <= start:
        return ""
    return prompt[start + len("[User History]"):end].strip()


def compute_profile_position_stats(cfg: dict) -> Dict[str, object]:
    from transformers import AutoTokenizer

    task = normalize_task(cfg.get("data", {}).get("task", "LaMP-2"))
    max_profile_tokens = int(cfg.get("prompt", {}).get("max_profile_tokens", 2048))
    samples = load_lamp_samples(cfg.get("data", {}))
    model_path = cfg.get("model", {}).get("path") or cfg.get("model", {}).get("model_path")
    if not model_path:
        raise ValueError("model.path is required for tokenizer-based profile analysis")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    bucket_names = ["0-25%", "25-50%", "50-75%", "75-100%"]
    bucket_totals = [0, 0, 0, 0]
    per_sample: List[dict] = []

    for sample in samples:
        prompt = build_prompt(sample, task, max_profile_tokens, selector="full_profile")
        text = _profile_text(prompt)
        ids = tokenizer(text, add_special_tokens=False).get("input_ids", [])
        n = len(ids)
        counts = []
        for i in range(4):
            lo = (n * i) // 4
            hi = (n * (i + 1)) // 4
            cnt = max(0, hi - lo)
            bucket_totals[i] += cnt
            counts.append(cnt)
        per_sample.append({
            "id": sample.get("id"),
            "profile_tokens": n,
            "bucket_token_counts": dict(zip(bucket_names, counts)),
            "bucket_token_ratios": {
                name: (round(cnt / n, 6) if n else 0.0)
                for name, cnt in zip(bucket_names, counts)
            },
        })

    total = sum(bucket_totals)
    return {
        "num_samples": len(samples),
        "max_profile_tokens": max_profile_tokens,
        "avg_profile_tokens": round(mean([r["profile_tokens"] for r in per_sample]), 4) if per_sample else 0,
        "bucket_token_counts": dict(zip(bucket_names, bucket_totals)),
        "bucket_token_ratios": {
            name: (round(cnt / total, 6) if total else 0.0)
            for name, cnt in zip(bucket_names, bucket_totals)
        },
        "per_sample": per_sample,
    }

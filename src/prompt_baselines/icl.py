"""In-context learning prompt baseline."""
from __future__ import annotations

import hashlib
import random
from typing import List

from src.prompt_baselines.prompt_templates import (
    build_instruction_prompt,
    history_id,
    history_timestamp,
    render_history,
)


def _stable_seed(seed: int, sample_id: str) -> int:
    digest = hashlib.sha256(str(sample_id).encode("utf-8")).hexdigest()
    return int(seed) + int(digest[:8], 16)


def select_icl_examples(sample: dict, k: int, strategy: str = "recent", seed: int = 42) -> List[dict]:
    rows = [{"index": i, "id": history_id(sample, item, i), "item": item} for i, item in enumerate(sample.get("profile", []) or [])]
    if not rows or k <= 0:
        return []
    strategy = str(strategy or "recent").lower()
    if strategy in {"recent", "recent_k"}:
        rows.sort(key=lambda r: (history_timestamp(r["item"], r["index"]), r["index"]), reverse=True)
    elif strategy in {"random", "random_k"}:
        rng = random.Random(_stable_seed(seed, sample.get("id", sample.get("user_id", ""))))
        rng.shuffle(rows)
    else:
        raise ValueError(f"Unknown ICL strategy: {strategy}")
    return rows[: int(k)]


def build_icl_prompt(sample: dict, task: str, cfg: dict) -> dict:
    k = int(cfg.get("icl_k", 5) or 5)
    strategy = str(cfg.get("icl_strategy", "recent")).lower()
    seed = int(cfg.get("seed", 42) or 42)
    selected = select_icl_examples(sample, k=k, strategy=strategy, seed=seed)
    max_history_tokens = cfg.get("max_history_tokens")
    history_text = render_history(task, sample, selected, cfg=cfg, max_tokens=max_history_tokens)
    return {
        "prompt": build_instruction_prompt(task, sample, cfg, history_text=history_text),
        "selected_history_ids": [r["id"] for r in selected],
        "history_candidate_ids": [history_id(sample, item, i) for i, item in enumerate(sample.get("profile", []) or [])],
        "requested_k": k,
        "actual_selected_k": len(selected),
        "seed": seed,
        "icl_strategy": strategy,
        "history_text": history_text,
        "retrieval_scores": [],
        "profile": "",
        "profile_prompt": "",
        "history_source": f"icl_{strategy}",
    }

"""Profile Augmentation Generation prompt baseline."""
from __future__ import annotations

from src.prompt_baselines.prompt_templates import build_pag_prompt as render_pag_prompt
from src.prompt_baselines.prompt_templates import build_proper_style_pag_prompt as render_proper_style_pag_prompt
from src.prompt_baselines.prompt_templates import history_id, render_history, word_truncate
from src.prompt_baselines.rag import retrieve_history


def _all_history(sample: dict) -> list:
    return [{"index": i, "id": history_id(sample, item, i), "item": item} for i, item in enumerate(sample.get("profile", []) or [])]


def build_pag_baseline_prompt(sample: dict, task: str, cfg: dict, profiles: dict, use_rag: bool = False) -> dict:
    user_id = str(sample.get("user_id", sample.get("id", "")))
    profile_row = profiles.get(user_id, {})
    profile = word_truncate(str(profile_row.get("profile", "")), cfg.get("max_profile_tokens", 512))
    selected = []
    scores = []
    source = "pag_history"
    requested_k = int(cfg.get("rag_k", 5) or 5) if use_rag else None
    if use_rag:
        selected = retrieve_history(
            sample,
            task,
            k=requested_k,
            retriever=str(cfg.get("retriever", "bm25")).lower(),
            cfg=cfg,
        )
        scores = [r.get("score", 0.0) for r in selected]
        source = "pag_rag"
    else:
        mode = str(cfg.get("pag_history_mode", "truncated")).lower()
        if mode in {"empty", "none", "no_history"}:
            selected = []
            source = "pag_empty_history"
        else:
            selected = _all_history(sample)
            source = f"pag_{mode}_history"
    max_tokens = None
    if use_rag or str(cfg.get("pag_history_mode", "truncated")).lower() == "truncated":
        max_tokens = int(cfg.get("max_history_tokens", 1536) or 1536)
    history_text = render_history(task, sample, selected, cfg=cfg, max_tokens=max_tokens)
    return {
        "prompt": render_pag_prompt(task, sample, cfg, profile=profile, history_text=history_text),
        "selected_history_ids": [r["id"] for r in selected],
        "retrieved_history_ids": [r["id"] for r in selected] if use_rag else [],
        "history_candidate_ids": [history_id(sample, item, i) for i, item in enumerate(sample.get("profile", []) or [])],
        "requested_k": requested_k if requested_k is not None else len(selected),
        "actual_selected_k": len(selected),
        "retrieval_scores": scores,
        "history_text": history_text,
        "profile": profile,
        "profile_prompt": profile_row.get("profile_prompt", ""),
        "profile_is_cached": profile_row.get("is_cached", False),
        "history_source": source,
    }



def build_majority_profile_pag_prompt(sample: dict, task: str, cfg: dict, profiles: dict) -> dict:
    """Legacy lightweight profile prior PAG: majority/weak profile + truncated history."""
    return build_pag_baseline_prompt(sample, task, cfg, profiles, use_rag=False)


def build_proper_style_pag_prompt(sample: dict, task: str, cfg: dict, profiles: dict) -> dict:
    """PROPER/Tan-style PAG approximation: rich profile + top-1 retrieved history."""
    user_id = str(sample.get("user_id", sample.get("id", "")))
    profile_row = profiles.get(user_id, {})
    profile = word_truncate(str(profile_row.get("profile", "")), cfg.get("max_profile_tokens", 512))
    requested_k = int(cfg.get("proper_style_pag_k", cfg.get("proper_style_pag_retrieval_k", 1)) or 1)
    requested_k = max(1, requested_k)
    selected = retrieve_history(
        sample,
        task,
        k=requested_k,
        retriever=str(cfg.get("retriever", "bm25")).lower(),
        cfg=cfg,
    )[:1]
    max_tokens = int(cfg.get("proper_style_pag_history_tokens", cfg.get("max_retrieved_history_tokens", 512)) or 512)
    history_text = render_history(task, sample, selected, cfg=cfg, max_tokens=max_tokens)
    return {
        "prompt": render_proper_style_pag_prompt(task, sample, cfg, profile=profile, history_text=history_text),
        "selected_history_ids": [r["id"] for r in selected],
        "retrieved_history_ids": [r["id"] for r in selected],
        "history_candidate_ids": [history_id(sample, item, i) for i, item in enumerate(sample.get("profile", []) or [])],
        "requested_k": requested_k,
        "actual_selected_k": len(selected),
        "retrieval_scores": [r.get("score", 0.0) for r in selected],
        "history_text": history_text,
        "profile": profile,
        "profile_prompt": profile_row.get("profile_prompt", ""),
        "profile_is_cached": profile_row.get("is_cached", False),
        "history_source": "proper_style_pag_top1_bm25",
    }

"""Debug and summary helpers for prompt baselines x KV compression."""
from __future__ import annotations

from collections import Counter
from statistics import mean
from typing import Iterable, List, Optional

from src.prompt_baselines.prompt_templates import clean_text, query_text_for_task
from src.utils.io import write_json


COMPRESSED_KV_METHODS = {"window_kv", "streamingllm_approx", "h2o_shared"}


def _to_float(value) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except Exception:
        return None


def _token_set(text: str) -> set[str]:
    import re

    return set(re.findall(r"[a-z0-9]+", clean_text(text).lower()))


def _query_tail_check(task: str, sample: dict, tail_text: str) -> tuple[Optional[bool], str]:
    query = query_text_for_task(task, sample)
    if not query:
        return None, "empty query after task-specific extraction"
    if clean_text(query).lower() in clean_text(tail_text).lower():
        return True, "substring"
    q_tokens = _token_set(query)
    tail_tokens = _token_set(tail_text)
    if not q_tokens:
        return None, "query has no alphanumeric tokens"
    overlap = len(q_tokens & tail_tokens) / max(1, len(q_tokens))
    return overlap >= 0.7, f"token_overlap={overlap:.3f}"


def retained_prompt_indices(policy, original_prompt_len: int, method: str) -> tuple[List[int], bool]:
    if method == "full_kv":
        return list(range(int(original_prompt_len or 0))), True
    positions = [int(x) for x in getattr(policy, "keep_positions", []) if int(x) < int(original_prompt_len or 0)]
    if positions:
        return sorted(set(positions)), True
    if method == "window_kv":
        budget = int(getattr(policy, "kv_budget", 0) or 0)
        start = max(0, int(original_prompt_len or 0) - budget)
        return list(range(start, int(original_prompt_len or 0))), False
    debug = getattr(policy, "last_debug", {}) or {}
    for key in ("kept_indices", "keep_indices", "position_ids_after"):
        vals = debug.get(key)
        if vals:
            return sorted({int(x) for x in vals if int(x) < int(original_prompt_len or 0)}), False
    return [], False


def kv_retention_row(
    *,
    task: str,
    sample: dict,
    prompt_method: str,
    kv_method: str,
    prompt: str,
    prompt_tokens: int,
    stats: dict,
    policy,
    cfg: dict,
) -> dict:
    original = int(stats.get("original_prompt_kv_len") or prompt_tokens or 0)
    indices, exact = retained_prompt_indices(policy, original, kv_method)
    fallback_retained = int(stats.get("retained_prompt_kv_len", stats.get("retained_kv_len", original)) or 0)
    retained = len(indices) if indices else fallback_retained
    tail = prompt[-800:]
    query_ok, query_note = _query_tail_check(task, sample, tail)
    tail_window = list(range(max(0, original - 16), original))
    retained_set = set(indices)
    sink_size = int(cfg.get("sink_size", getattr(policy, "sink_size", 0)) or 0)
    sink_window = list(range(min(sink_size, original)))
    retains_sinks = all(index in retained_set for index in sink_window) if sink_window else True
    retains_prompt_tail = all(x in retained_set for x in tail_window) if tail_window else True
    return {
        "task": task,
        "sample_id": sample.get("id"),
        "user_id": sample.get("user_id"),
        "prompt_method": prompt_method,
        "kv_method": kv_method,
        "original_kv_len": original,
        "attn_backend": stats.get("attn_backend"),
        "has_attention_stats": stats.get("has_attention_stats"),
        "valid_attention_stats": stats.get("valid_attention_stats"),
        "num_attention_layers": stats.get("num_attention_layers"),
        "attention_shape_summary": stats.get("attention_shape_summary"),
        "heavy_score_nonzero_rate": stats.get("heavy_score_nonzero_rate"),
        "heavy_score_std": stats.get("heavy_score_std"),
        "heavy_indices_count": stats.get("heavy_indices_count"),
        "recent_indices_count": stats.get("recent_indices_count"),
        "short_sequence_exception": stats.get("short_sequence_exception"),
        "retained_kv_len": retained,
        "compression_ratio": round(retained / original, 6) if original else 1.0,
        "kv_budget": cfg.get("kv_budget"),
        "sink_size": cfg.get("sink_size"),
        "recent_size": cfg.get("recent_size"),
        "heavy_ratio": cfg.get("heavy_ratio"),
        "prompt_char_len": len(prompt),
        "prompt_token_len": prompt_tokens,
        "retained_token_indices_preview": indices[:16],
        "retained_token_indices_tail": indices[-16:],
        "retained_indices_exact": exact,
        "retains_prompt_tail": retains_prompt_tail,
        "prompt_tail_token_window": tail_window,
        "tail_retention_pass": retains_prompt_tail,
        "contains_user_profile": "User Profile:" in prompt or "### User Profile" in prompt,
        "sink_retention_pass": retains_sinks,
        "recent_retention_pass": retains_prompt_tail,
        "contains_user_history": "User History:" in prompt or "### User History" in prompt,
        "contains_user_instruction": "User Instruction:" in prompt or "### User Instruction" in prompt,
        "contains_current_query": query_ok,
        "contains_current_query_check_note": query_note,
        "user_instruction_at_tail": "User Instruction" in tail,
        "tail_prompt_text": tail,
    }


def compression_status(
    *,
    prompt_method: str,
    kv_method: str,
    avg_original: Optional[float],
    avg_retained: Optional[float],
    trigger_rate: float,
    instruction_rate: float,
    query_rate: float,
    tail_retention_rate: float,
    kv_budget: Optional[int],
) -> str:
    if kv_method == "full_kv":
        return "FULL_KV_REFERENCE"
    if kv_method == "streamingllm_approx":
        if avg_original is not None and kv_budget is not None and avg_original <= int(kv_budget) and trigger_rate < 0.05:
            return "NO_COMPRESSION_TRIGGERED_SHORT_PROMPT"
        if tail_retention_rate < 0.0:
            return "WARN_MISSING_TOKEN_LEVEL_RETENTION_STATS"
        if tail_retention_rate < 1.0:
            return "DEBUG_REQUIRED"
        if trigger_rate >= 0.8:
            return "COMPRESSED"
        if trigger_rate > 0.0:
            return "PARTIAL_COMPRESSION"
        return "NO_COMPRESSION_TRIGGERED"
    if avg_original is not None and kv_budget is not None and avg_original <= int(kv_budget) and trigger_rate < 0.05:
        return "NO_COMPRESSION_TRIGGERED_SHORT_PROMPT"
    if instruction_rate < 1.0 or query_rate < 1.0 or (kv_method != "full_kv" and tail_retention_rate < 1.0):
        return "DEBUG_REQUIRED"
    if trigger_rate >= 0.8:
        return "COMPRESSED"
    if trigger_rate > 0.0:
        return "PARTIAL_COMPRESSION"
    return "NO_COMPRESSION_TRIGGERED"


def apply_debug_summary(rows: List[dict], debug_rows: List[dict], kv_cfg: dict) -> None:
    debug_by_key: dict[tuple[str, str], list[dict]] = {}
    for row in debug_rows:
        debug_by_key.setdefault((row.get("prompt_method"), row.get("kv_method")), []).append(row)
    for row in rows:
        key = (row.get("prompt_method"), row.get("kv_method"))
        dbg = debug_by_key.get(key, [])
        compressed = [d for d in dbg if int(d.get("retained_kv_len", 0) or 0) < int(d.get("original_kv_len", 0) or 0)]
        trigger_rate = len(compressed) / max(1, len(dbg)) if dbg else 0.0
        inst_vals = [d.get("contains_user_instruction") is True and d.get("user_instruction_at_tail") is True for d in dbg]
        query_vals = [d.get("contains_current_query") is True for d in dbg]
        tail_vals = [d.get("retains_prompt_tail") is True for d in dbg]
        instruction_rate = sum(inst_vals) / max(1, len(inst_vals)) if inst_vals else 0.0
        query_rate = sum(query_vals) / max(1, len(query_vals)) if query_vals else 0.0
        tail_retention_rate = sum(tail_vals) / max(1, len(tail_vals)) if tail_vals else -1.0
        avg_original = _to_float(row.get("avg_original_prompt_kv_len"))
        avg_retained = _to_float(row.get("avg_retained_kv_len"))
        row["compression_triggered"] = trigger_rate >= 0.8
        row["compression_status"] = compression_status(
            prompt_method=str(row.get("prompt_method")),
            kv_method=str(row.get("kv_method")),
            avg_original=avg_original,
            avg_retained=avg_retained,
            trigger_rate=trigger_rate,
            instruction_rate=instruction_rate,
            query_rate=query_rate,
            tail_retention_rate=tail_retention_rate,
            kv_budget=kv_cfg.get("kv_budget"),
        )
        row["avg_compression_ratio"] = row.get("compression_ratio")
        row["avg_retention_drop_tokens"] = round((avg_original or 0.0) - (avg_retained or 0.0), 4)
        row["instruction_tail_check_pass_rate"] = round(instruction_rate, 4)
        row["query_tail_check_pass_rate"] = round(query_rate, 4)
        row["tail_retention_pass_rate"] = round(tail_retention_rate, 4)
        row["compression_trigger_rate"] = round(trigger_rate, 4)
        if row.get("kv_method") == "h2o_shared":
            row["kv_memory_note"] = (
                "correctness-oriented H2O-style shared-index baseline; uses attention statistics and may require "
                "output_attentions=True, so peak_memory may be higher than full_kv in sanity runs"
            )
        else:
            row["kv_memory_note"] = ""


def profile_cache_summary(path: str, task: str, tokenizer=None) -> dict:
    from src.utils.io import read_jsonl

    rows = read_jsonl(path) if path else []
    warnings = []
    required = {"task", "user_id", "profile", "profile_prompt", "num_history_items", "profile_model", "is_cached"}
    profiles = [clean_text(r.get("profile", "")) for r in rows]
    token_counts = []
    for profile in profiles:
        if tokenizer is not None:
            token_counts.append(int(len(tokenizer(profile, add_special_tokens=False).get("input_ids", []))))
        else:
            token_counts.append(len(profile.split()))
    empty_count = sum(1 for p in profiles if not p)
    counts = Counter(profiles)
    duplicate_ratio = (max(counts.values()) / max(1, len(profiles))) if profiles else 0.0
    all_required = all(required.issubset(set(r.keys())) for r in rows)
    task_specific = all(str(r.get("task")) == task and task in str(r.get("profile_prompt", "")) for r in rows)
    cached_profile_count = sum(1 for r in rows if bool(r.get("is_cached")))
    cache_used = bool(rows)
    if task == "LaMP-2" and token_counts and mean(token_counts) <= 8:
        warnings.append("LaMP-2 profile is intentionally short; verify it is not degenerated into a constant label.")
    if duplicate_ratio >= 0.8 and len(profiles) > 1:
        warnings.append("High duplicate_profile_ratio; profile may be degenerated into a near-constant string.")
    return {
        "task": task,
        "num_profiles": len(rows),
        "empty_profile_count": empty_count,
        "duplicate_profile_ratio": round(duplicate_ratio, 4),
        "avg_profile_tokens": round(mean(token_counts), 4) if token_counts else 0,
        "min_profile_tokens": min(token_counts) if token_counts else 0,
        "max_profile_tokens": max(token_counts) if token_counts else 0,
        "all_required_fields_present": all_required,
        "profile_prompt_task_specific": task_specific,
        "cache_used": cache_used,
        "cached_profile_count": cached_profile_count,
        "warnings": warnings,
    }


def write_profile_cache_summary(path: str, task: str, out_path: str, tokenizer=None) -> dict:
    summary = profile_cache_summary(path, task, tokenizer=tokenizer)
    write_json(out_path, summary)
    return summary

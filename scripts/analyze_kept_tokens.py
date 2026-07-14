"""Analyze kept-token sources from existing KV debug outputs."""
from __future__ import annotations

import json
import os
from statistics import mean
from typing import Dict, List


def _load_records(path: str) -> List[dict]:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    return obj.get("records", []) if isinstance(obj, dict) else []


def _ratio(num: int, den: int) -> float:
    return round(num / den, 6) if den else 0.0


def _streaming_stats(records: List[dict]) -> Dict[str, object]:
    rows = []
    for r in records:
        kept = [int(x) for x in (r.get("kept_indices") or [])]
        original = [int(x) for x in (r.get("original_positions") or [])]
        sink_size = int(r.get("sink_size") or 4)
        recent_size = int(r.get("recent_size") or max(0, int(r.get("effective_kv_budget") or 1024) - sink_size))
        sink = set(original[:sink_size])
        recent = set(original[-recent_size:])
        kept_set = set(kept)
        sink_count = len(kept_set & sink)
        recent_count = len(kept_set & recent)
        middle_count = len(kept_set - sink - recent)
        rows.append({
            "sample_id": r.get("sample_id"),
            "kept_tokens": len(kept),
            "sink_tokens": sink_count,
            "middle_tokens": middle_count,
            "recent_tokens": recent_count,
            "sink_ratio": _ratio(sink_count, len(kept)),
            "middle_ratio": _ratio(middle_count, len(kept)),
            "recent_ratio": _ratio(recent_count, len(kept)),
            "whether_rope_reindexed": r.get("whether_rope_reindexed"),
        })
    return {
        "num_records": len(rows),
        "avg_kept_tokens": round(mean([r["kept_tokens"] for r in rows]), 4) if rows else 0,
        "avg_sink_tokens": round(mean([r["sink_tokens"] for r in rows]), 4) if rows else 0,
        "avg_middle_tokens": round(mean([r["middle_tokens"] for r in rows]), 4) if rows else 0,
        "avg_recent_tokens": round(mean([r["recent_tokens"] for r in rows]), 4) if rows else 0,
        "avg_sink_ratio": round(mean([r["sink_ratio"] for r in rows]), 6) if rows else 0,
        "avg_middle_ratio": round(mean([r["middle_ratio"] for r in rows]), 6) if rows else 0,
        "avg_recent_ratio": round(mean([r["recent_ratio"] for r in rows]), 6) if rows else 0,
        "per_sample": rows,
    }


def _h2o_stats(records: List[dict]) -> Dict[str, object]:
    rows = []
    for r in records:
        heavy = set(int(x) for x in (r.get("heavy_indices") or []))
        recent = set(int(x) for x in (r.get("recent_indices") or []))
        keep = set(int(x) for x in (r.get("keep_indices") or []))
        heavy_count = len(keep & heavy)
        recent_count = len(keep & recent)
        overlap_count = len(heavy & recent)
        other_count = len(keep - heavy - recent)
        rows.append({
            "sample_id": r.get("sample_id"),
            "kept_tokens": len(keep),
            "heavy_tokens": heavy_count,
            "recent_tokens": recent_count,
            "heavy_recent_overlap": overlap_count,
            "other_tokens": other_count,
            "heavy_ratio": _ratio(heavy_count, len(keep)),
            "recent_ratio": _ratio(recent_count, len(keep)),
            "heavy_outside_recent": len(heavy - recent),
            "shared_keep_indices_across_layers": r.get("shared_keep_indices_across_layers"),
        })
    return {
        "num_records": len(rows),
        "avg_kept_tokens": round(mean([r["kept_tokens"] for r in rows]), 4) if rows else 0,
        "avg_heavy_tokens": round(mean([r["heavy_tokens"] for r in rows]), 4) if rows else 0,
        "avg_recent_tokens": round(mean([r["recent_tokens"] for r in rows]), 4) if rows else 0,
        "avg_heavy_recent_overlap": round(mean([r["heavy_recent_overlap"] for r in rows]), 4) if rows else 0,
        "avg_heavy_outside_recent": round(mean([r["heavy_outside_recent"] for r in rows]), 4) if rows else 0,
        "avg_heavy_ratio": round(mean([r["heavy_ratio"] for r in rows]), 6) if rows else 0,
        "avg_recent_ratio": round(mean([r["recent_ratio"] for r in rows]), 6) if rows else 0,
        "per_sample": rows,
    }


def compute_kept_token_stats(run_root: str) -> Dict[str, object]:
    streaming_records = _load_records(os.path.join(run_root, "streamingllm_debug.json"))
    h2o_records = _load_records(os.path.join(run_root, "h2o_debug.json"))
    return {
        "run_root": run_root,
        "streamingllm_approx": _streaming_stats(streaming_records),
        "h2o_shared": _h2o_stats(h2o_records),
    }

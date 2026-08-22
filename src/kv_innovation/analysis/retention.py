"""Prompt-end semantic-region retention adapters for strict KV traces."""
from __future__ import annotations

import gzip
import json
from pathlib import Path


STREAMING = "streamingllm_strict_candidate"
H2O = "h2o_strict_candidate"
EXPECTED_H2O_LAYOUTS = 28 * 4


def load_trace(path: Path) -> dict:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(path.read_text(encoding="utf-8"))


def _cache_payload(trace: dict) -> dict:
    return trace.get("cache_snapshot", trace)


def _streaming_prompt_end(cache: dict, prompt_length: int) -> tuple[list[set[int]], dict]:
    rows = [row for row in cache.get("position_trace", []) if int(row.get("logical_position", -1)) == prompt_length - 1]
    if len(rows) != 1:
        raise RuntimeError(f"STREAMING_PROMPT_END_ROW_COUNT_MISMATCH: {len(rows)}")
    row = rows[0]
    retained = {int(value) for value in row.get("retained_positions", [])}
    if any(value < 0 or value >= prompt_length for value in retained):
        raise RuntimeError("STREAMING_PROMPT_END_POSITION_OUT_OF_RANGE")
    extra = {
        "sink_positions": sorted(int(value) for value in row.get("sink_positions", []) if 0 <= int(value) < prompt_length),
        "recent_positions": sorted(int(value) for value in row.get("recent_positions", []) if 0 <= int(value) < prompt_length),
    }
    return [retained], extra


def _h2o_prompt_end(cache: dict, prompt_length: int, budget: int) -> tuple[list[set[int]], dict]:
    if prompt_length <= budget:
        layouts = [set(range(prompt_length)) for _ in range(EXPECTED_H2O_LAYOUTS)]
        return layouts, {"layout_keys": [(layer, head) for layer in range(28) for head in range(4)]}
    events = [
        row for row in cache.get("h2o_retention_events", [])
        if row.get("phase") == "initial_prefill_selection"
        and int(row.get("logical_position", -1)) == prompt_length - 1
    ]
    if len(events) != 1:
        raise RuntimeError(f"H2O_INITIAL_PREFILL_EVENT_COUNT_MISMATCH: {len(events)}")
    heads = events[0].get("heads", [])
    if len(heads) != EXPECTED_H2O_LAYOUTS:
        raise RuntimeError(f"H2O_LAYOUT_COUNT_MISMATCH: {len(heads)}")
    by_key: dict[tuple[int, int], set[int]] = {}
    universe = set(range(prompt_length))
    for row in heads:
        key = (int(row["layer"]), int(row["kv_head"]))
        if key in by_key:
            raise RuntimeError(f"H2O_DUPLICATE_LAYOUT: {key}")
        evicted = {int(value) for value in row.get("evicted_positions", [])}
        if not evicted <= universe:
            raise RuntimeError(f"H2O_EVICTED_POSITION_OUT_OF_RANGE: {key}")
        retained = universe - evicted
        if len(retained) != budget:
            raise RuntimeError(f"H2O_PROMPT_END_BUDGET_MISMATCH: {key} retained={len(retained)} budget={budget}")
        by_key[key] = retained
    expected_keys = {(layer, head) for layer in range(28) for head in range(4)}
    if set(by_key) != expected_keys:
        raise RuntimeError("H2O_LAYOUT_KEY_UNIVERSE_MISMATCH")
    keys = sorted(by_key)
    return [by_key[key] for key in keys], {"layout_keys": keys}


def prompt_end_layouts(trace: dict, policy: str, prompt_length: int, budget: int) -> tuple[list[set[int]], dict]:
    cache = _cache_payload(trace)
    trace_policy = trace.get("policy", trace.get("policy_name", cache.get("policy")))
    if trace_policy and trace_policy != policy:
        raise RuntimeError(f"TRACE_POLICY_MISMATCH: expected={policy} got={trace_policy}")
    trace_tokens = trace.get("prompt_token_ids")
    if trace_tokens is not None and len(trace_tokens) != prompt_length:
        raise RuntimeError("TRACE_PROMPT_TOKEN_LENGTH_MISMATCH")
    if policy == STREAMING:
        layouts, extra = _streaming_prompt_end(cache, prompt_length)
    elif policy == H2O:
        layouts, extra = _h2o_prompt_end(cache, prompt_length, budget)
    else:
        raise RuntimeError(f"UNSUPPORTED_COMPRESSED_POLICY: {policy}")
    expected_length = min(prompt_length, budget)
    if any(len(layout) != expected_length for layout in layouts):
        raise RuntimeError("PROMPT_END_LAYOUT_LENGTH_MISMATCH")
    return layouts, extra


def region_retention_rows(
    region_weights: dict[str, list[float]],
    layouts: list[set[int]],
    prompt_length: int,
    sink_positions: list[int] | None = None,
    recent_positions: list[int] | None = None,
) -> list[dict]:
    if not layouts:
        raise RuntimeError("NO_RETENTION_LAYOUTS")
    if any(len(weights) != prompt_length for weights in region_weights.values()):
        raise RuntimeError("REGION_WEIGHT_PROMPT_LENGTH_MISMATCH")
    layout_count = len(layouts)
    coverage = [sum(index in layout for layout in layouts) / layout_count for index in range(prompt_length)]
    union = set().union(*layouts)
    intersection = set.intersection(*layouts)
    overall_retention = sum(len(layout) for layout in layouts) / (layout_count * max(1, prompt_length))
    sink = set(sink_positions or [])
    recent = set(recent_positions or [])
    rows = []
    for region, weights in sorted(region_weights.items()):
        token_count = sum(weights)
        if token_count <= 0:
            continue
        retained_per_layout = [sum(weights[index] for index in layout) for layout in layouts]
        retained_mean = sum(retained_per_layout) / layout_count
        ratio = retained_mean / token_count
        union_count = sum(weights[index] for index in union)
        intersection_count = sum(weights[index] for index in intersection)
        weighted_coverage = sum(weight * coverage[index] for index, weight in enumerate(weights)) / token_count
        position_mean = sum(
            weight * index / max(1, prompt_length - 1)
            for index, weight in enumerate(weights)
        ) / token_count
        rows.append({
            "region": region,
            "region_token_count": token_count,
            "region_retained_count": retained_mean,
            "region_retention_ratio": ratio,
            "overall_retention_ratio": overall_retention,
            "region_retention_enrichment": ratio / overall_retention if overall_retention > 0 else None,
            "entry_weighted_retention_ratio": ratio,
            "token_union_retained_count": union_count,
            "token_union_retention_ratio": union_count / token_count,
            "token_intersection_retained_count": intersection_count,
            "token_intersection_retention_ratio": intersection_count / token_count,
            "region_mean_layout_coverage": weighted_coverage,
            "layout_count": layout_count,
            "region_sink_count": sum(weights[index] for index in sink),
            "region_recent_count": sum(weights[index] for index in recent),
            "region_mean_normalized_position": position_mean,
        })
    return rows

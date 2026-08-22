"""Deterministic offline shared/complement page selection.

This module has no model, tokenizer, generation, or outcome dependency. It
operates on frozen page masses and semantic page compositions only.
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence


CORE_REGIONS = (
    "SYSTEM_OR_TASK_INSTRUCTION",
    "OUTPUT_CONSTRAINT",
    "CANDIDATE_OR_LABEL_SPACE",
)
REGIONS = (
    "SYSTEM_OR_TASK_INSTRUCTION", "USER_PROFILE", "RETRIEVED_HISTORY",
    "ICL_HISTORY", "CURRENT_QUERY", "CURRENT_CONTENT",
    "CANDIDATE_OR_LABEL_SPACE", "OUTPUT_CONSTRAINT", "STRUCTURAL_DELIMITER", "OTHER",
)
SUPPORTED_POLICIES = frozenset({
    "query_only_topk", "history_only_topk", "profile_only_topk", "naive_union_truncated",
    "weak_weighted_score", "shared_only", "shared_plus_query_complement",
    "shared_plus_persona_complement", "full_shared_complement",
})


def _ordered_desc(scores: Sequence[float], candidates: Sequence[int] | None = None) -> list[int]:
    candidates = list(range(len(scores))) if candidates is None else [int(x) for x in candidates]
    return sorted(candidates, key=lambda index: (-float(scores[index]), index))


def top_k(scores: Sequence[float], budget: int) -> tuple[int, ...]:
    if budget < 0:
        raise ValueError("NEGATIVE_PAGE_BUDGET")
    return tuple(_ordered_desc(scores)[:min(int(budget), len(scores))])


def _core_score(page: Mapping[str, object]) -> float:
    composition = page["page_region_composition"]
    return float(sum(float(composition.get(region, 0.0)) for region in CORE_REGIONS))


def _page_for_token(page_metadata: Sequence[Mapping[str, object]], token_index: int) -> int:
    """Return the page whose frozen half-open token interval contains a token."""
    for index, page in enumerate(page_metadata):
        start = int(page["absolute_start_position"])
        end = int(page["page_end_token_exclusive"])
        if start <= int(token_index) < end:
            return index
    raise ValueError(f"CURRENT_ANCHOR_OUTSIDE_PAGE_UNIVERSE: {token_index}")


def protected_core(page_metadata: Sequence[Mapping[str, object]], current_anchor_indices: Sequence[int], budget: int) -> tuple[tuple[int, ...], dict]:
    if budget < 0:
        raise ValueError("NEGATIVE_PAGE_BUDGET")
    core = [index for index, page in enumerate(page_metadata) if _core_score(page) > 0.0]
    support = _page_for_token(page_metadata, min(int(index) for index in current_anchor_indices)) if current_anchor_indices else None
    if support is not None and support not in core:
        core.append(support)
    core = sorted(set(core))
    overflow = len(core) > budget
    if overflow:
        ranked = sorted(core, key=lambda index: (-_core_score(page_metadata[index]), index))[:budget]
        return tuple(ranked), {
            "status": "CORE_OVERFLOW", "core_size": len(core), "protected_count": len(ranked),
            "support_page": support, "core_page_ids": list(core), "protected_page_ids": list(ranked),
        }
    return tuple(core), {
        "status": "PASS", "core_size": len(core), "protected_count": len(core),
        "support_page": support, "core_page_ids": list(core), "protected_page_ids": list(core),
    }


def _normalize(values: Sequence[float]) -> list[float]:
    values = [float(value) for value in values]
    if not values or any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("INVALID_UTILITY_VECTOR")
    total = sum(values)
    if not math.isfinite(total) or total <= 0:
        raise ValueError("ZERO_UTILITY_VECTOR")
    return [value / total for value in values]


def _validate_vectors(vectors: Mapping[str, Sequence[float]]) -> int:
    if "query" not in vectors or "history" not in vectors:
        raise ValueError("QUERY_HISTORY_REQUIRED")
    count = len(vectors["query"])
    if count == 0 or any(len(values) != count for values in vectors.values()):
        raise ValueError("UTILITY_PAGE_COUNT_MISMATCH")
    return count


def select_pages(
    vectors: Mapping[str, Sequence[float]], page_metadata: Sequence[Mapping[str, object]],
    current_anchor_indices: Sequence[int], budget: int, policy: str,
) -> dict:
    """Select exactly a matched page budget and return auditable metadata."""
    if policy not in SUPPORTED_POLICIES:
        raise ValueError(f"UNKNOWN_SELECTION_POLICY: {policy}")
    count = _validate_vectors(vectors)
    if len(page_metadata) != count:
        raise ValueError("PAGE_METADATA_COUNT_MISMATCH")
    budget = min(int(budget), count)
    if budget < 0:
        raise ValueError("NEGATIVE_PAGE_BUDGET")
    q = _normalize(vectors["query"])
    h = _normalize(vectors["history"])
    g = _normalize(vectors["profile"]) if "profile" in vectors else None
    persona = _normalize([(h[index] + (g[index] if g is not None else h[index])) / 2 for index in range(count)])
    core, core_meta = protected_core(page_metadata, current_anchor_indices, budget)
    selected = list(core)
    if core_meta["status"] == "CORE_OVERFLOW":
        return _result(selected, budget, policy, core_meta, q, h, g, persona, 0.0)

    remaining = budget - len(selected)
    overlap = [min(q[index], persona[index]) for index in range(count)]
    overlap_mass = sum(overlap)
    shared_slots = min(remaining, int(math.floor(remaining * overlap_mass + 0.5)))
    candidates = [index for index in range(count) if index not in selected]
    if policy in {"query_only_topk", "history_only_topk", "profile_only_topk"}:
        source = {"query_only_topk": q, "history_only_topk": h, "profile_only_topk": g}[policy]
        if source is None:
            raise ValueError("PROFILE_POLICY_REQUIRES_PROFILE_VECTOR")
        selected = list(top_k(source, budget))
        return _result(selected, budget, policy, core_meta, q, h, g, persona, overlap_mass)

    if policy == "naive_union_truncated":
        lists = [list(top_k(q, budget)), list(top_k(h, budget))]
        if g is not None:
            lists.append(list(top_k(g, budget)))
        union = sorted(set().union(*lists))
        selected = union[:budget]
        if len(selected) < budget:
            selected.extend(index for index in _ordered_desc(q) if index not in selected)
            selected = selected[:budget]
        return _result(selected, budget, policy, core_meta, q, h, g, persona, overlap_mass)

    if policy == "weak_weighted_score":
        score = [(0.5 * q[index] + 0.25 * h[index] + (0.25 * g[index] if g is not None else 0.25 * h[index])) for index in range(count)]
        selected = list(top_k(score, budget))
        return _result(selected, budget, policy, core_meta, q, h, g, persona, overlap_mass)

    shared_candidates = sorted(candidates, key=lambda index: (-overlap[index], index))
    if policy in {"shared_only", "full_shared_complement", "shared_plus_query_complement", "shared_plus_persona_complement"}:
        selected.extend(shared_candidates[:shared_slots])
    if policy == "shared_only":
        # This ablation intentionally has no marginal-utility oracle.  Fill
        # unused slots by frozen page-id order so it remains budget-compliant.
        selected.extend(index for index in range(count) if index not in selected)
        return _result(selected[:budget], budget, policy, core_meta, q, h, g, persona, overlap_mass)

    while len(selected) < budget:
        candidates = [index for index in range(count) if index not in selected]
        if not candidates:
            break
        q_den = 1.0 + sum(q[index] for index in selected)
        h_den = 1.0 + sum(h[index] for index in selected)
        g_den = 1.0 + sum(g[index] for index in selected) if g is not None else None
        if policy == "shared_plus_query_complement":
            gains = {index: q[index] / q_den for index in candidates}
        elif policy == "shared_plus_persona_complement":
            gains = {index: max(h[index] / h_den, (g[index] / g_den if g is not None else h[index] / h_den)) for index in candidates}
        else:
            gains = {index: max(q[index] / q_den, h[index] / h_den, (g[index] / g_den if g is not None else 0.0)) for index in candidates}
        selected.append(max(candidates, key=lambda index: (gains[index], q[index] + h[index] + (g[index] if g is not None else 0.0), -index)))
    return _result(selected, budget, policy, core_meta, q, h, g, persona, overlap_mass)


def _result(selected: Sequence[int], budget: int, policy: str, core_meta: dict, q: Sequence[float], h: Sequence[float], g: Sequence[float] | None, persona: Sequence[float], overlap_mass: float) -> dict:
    selected = tuple(sorted(set(int(index) for index in selected)))
    if len(selected) != budget:
        raise ValueError(f"BUDGET_INVARIANT_FAILURE: {policy}: {len(selected)} != {budget}")
    q_top, h_top, p_top = set(top_k(q, budget)), set(top_k(h, budget)), set(top_k(persona, budget))
    g_top = set(top_k(g, budget)) if g is not None else set()
    selected_set = set(selected)
    shared_set = q_top & p_top
    q_comp = q_top - p_top
    p_comp = p_top - q_top
    def mass(values, indices):
        return float(sum(values[index] for index in indices))
    core_page_ids = set(int(index) for index in core_meta.get("core_page_ids", []))
    protected_page_ids = set(int(index) for index in core_meta.get("protected_page_ids", []))
    protected_selected_count = len(selected_set & protected_page_ids)
    return {
        "policy": policy, "budget_pages": budget, "selected_page_ids": list(selected),
        "selected_count": len(selected), "budget_utilization": len(selected) / max(1, budget),
        "protected_core_status": core_meta["status"], "protected_core_page_count": core_meta["protected_count"],
        "protected_core_selected_count": protected_selected_count,
        "protected_core_coverage": len(selected_set & core_page_ids) / max(1, len(core_page_ids)),
        "query_topk_overlap": len(selected_set & q_top) / max(1, len(selected_set | q_top)),
        "history_topk_overlap": len(selected_set & h_top) / max(1, len(selected_set | h_top)),
        "profile_topk_overlap": (len(selected_set & g_top) / max(1, len(selected_set | g_top))) if g is not None else None,
        "persona_topk_overlap": len(selected_set & p_top) / max(1, len(selected_set | p_top)),
        "shared_topk_overlap": len(selected_set & shared_set) / max(1, len(shared_set)),
        "query_complement_coverage": mass(q, selected_set & q_comp) / max(1e-12, mass(q, q_comp)),
        "history_complement_coverage": mass(h, selected_set - q_top) / max(1e-12, mass(h, set(range(len(h))) - q_top)),
        "profile_complement_coverage": (mass(g, selected_set - q_top) / max(1e-12, mass(g, set(range(len(g))) - q_top))) if g is not None else None,
        "persona_complement_coverage": mass(persona, selected_set & p_comp) / max(1e-12, mass(persona, p_comp)),
        "shared_utility_coverage": mass(overlap_vector(q, persona), selected_set) / max(1e-12, overlap_mass),
        "redundant_selection_rate": len(selected_set & q_top & p_top) / max(1, len(selected_set)),
        "overlap_coefficient": overlap_mass,
        "selected_page_ids_sorted": list(selected),
    }


def overlap_vector(query: Sequence[float], persona: Sequence[float]) -> list[float]:
    return [min(float(q), float(p)) for q, p in zip(query, persona)]

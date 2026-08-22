from __future__ import annotations

from pathlib import Path

import pytest

from src.kv_innovation.shared_complement import select_pages


def page(page_id: int, *, instruction: float = 0.0, query: float = 0.0) -> dict:
    composition = {
        "SYSTEM_OR_TASK_INSTRUCTION": instruction,
        "USER_PROFILE": 0.0,
        "RETRIEVED_HISTORY": 0.0,
        "ICL_HISTORY": 0.0,
        "CURRENT_QUERY": query,
        "CURRENT_CONTENT": 0.0,
        "CANDIDATE_OR_LABEL_SPACE": 0.0,
        "OUTPUT_CONSTRAINT": 0.0,
        "STRUCTURAL_DELIMITER": 0.0,
        "OTHER": 1.0 - instruction - query,
    }
    return {
        "page_id": page_id,
        "absolute_start_position": page_id * 16,
        "absolute_end_position": page_id * 16 + 15,
        "page_end_token_exclusive": page_id * 16 + 16,
        "page_region_composition": composition,
    }


def vectors(with_profile: bool = True) -> dict[str, list[float]]:
    result = {
        "query": [0.50, 0.25, 0.15, 0.10],
        "history": [0.10, 0.20, 0.30, 0.40],
    }
    if with_profile:
        result["profile"] = [0.40, 0.30, 0.20, 0.10]
    return result


def test_all_policies_are_deterministic_and_budget_exact() -> None:
    pages = [page(0, instruction=1.0), page(1), page(2), page(3, query=1.0)]
    policies = (
        "query_only_topk", "history_only_topk", "naive_union_truncated", "weak_weighted_score",
        "shared_only", "shared_plus_query_complement", "shared_plus_persona_complement", "full_shared_complement",
    )
    for policy in policies:
        first = select_pages(vectors(), pages, [48], 3, policy)
        second = select_pages(vectors(), pages, [48], 3, policy)
        assert first == second
        assert first["selected_count"] == 3
        assert len(first["selected_page_ids"]) == len(set(first["selected_page_ids"]))
        assert first["budget_utilization"] == 1.0


def test_protected_core_includes_constraint_and_current_support_page() -> None:
    pages = [page(0, instruction=1.0), page(1), page(2), page(3, query=1.0)]
    result = select_pages(vectors(), pages, [48], 3, "full_shared_complement")
    assert result["protected_core_status"] == "PASS"
    assert result["protected_core_page_count"] == 2
    assert result["protected_core_selected_count"] == 2
    assert result["protected_core_coverage"] == 1.0


def test_core_overflow_is_deterministic_and_budget_compliant() -> None:
    pages = [page(0, instruction=1.0), page(1, instruction=1.0), page(2, instruction=1.0), page(3)]
    result = select_pages(vectors(), pages, [0], 2, "full_shared_complement")
    assert result["protected_core_status"] == "CORE_OVERFLOW"
    assert result["selected_count"] == 2
    assert result["protected_core_coverage"] == pytest.approx(2 / 3)


def test_rag_profile_branch_is_explicitly_not_available() -> None:
    pages = [page(0), page(1), page(2), page(3)]
    with pytest.raises(ValueError, match="PROFILE_POLICY_REQUIRES_PROFILE_VECTOR"):
        select_pages(vectors(with_profile=False), pages, [0], 2, "profile_only_topk")


def test_unknown_policy_fails_closed() -> None:
    pages = [page(0), page(1), page(2), page(3)]
    with pytest.raises(ValueError, match="UNKNOWN_SELECTION_POLICY"):
        select_pages(vectors(), pages, [0], 2, "accidental_new_policy")


def test_selector_has_no_dataset_name_routing_or_outcome_dependency() -> None:
    source = Path(__file__).resolve().parents[2] / "src/kv_innovation/shared_complement.py"
    text = source.read_text(encoding="utf-8")
    assert "LaMP-" not in text
    for forbidden in ('["gold"', '["prediction"', '["outcome"', '["metric"'):
        assert forbidden not in text.lower()

"""Pure, offline unit coverage for the Stage B protocol-freeze helpers."""
from __future__ import annotations

from scripts.run_stage_b_protocol_freeze import (
    POLICIES,
    PRIMARY_BUDGET,
    allowed_space,
    generation_contract,
)


def test_stage_b_contract_has_only_three_paired_policies():
    assert POLICIES == (
        "full_kv_strict_backend",
        "streamingllm_strict_candidate",
        "h2o_strict_candidate",
    )
    assert PRIMARY_BUDGET == 384


def test_lamp1_candidate_space_is_per_sample_and_exact():
    candidates, labels = allowed_space("LaMP-1", {"query": "choose [1]: \"first\" [2]: \"second\""})
    assert candidates == ["[1]", "[2]"]
    assert labels == []


def test_lamp2_and_lamp3_use_frozen_discrete_spaces():
    candidates2, labels2 = allowed_space("LaMP-2", {})
    candidates3, labels3 = allowed_space("LaMP-3", {})
    assert candidates2 == []
    assert len(labels2) == 15
    assert candidates3 == []
    assert labels3 == ["1", "2", "3", "4", "5"]


def test_generation_contract_is_greedy_and_fixed():
    contract = generation_contract({"generation": {"max_new_tokens": 32, "do_sample": True, "temperature": 0.9}})
    assert contract["max_new_tokens"] == 32
    assert contract["do_sample"] is False
    assert contract["temperature"] == 0.0
    assert contract["batch_size"] == 1

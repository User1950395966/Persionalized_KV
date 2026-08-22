"""Offline checks for the Stage B artifact-first strict-runner contract."""
from __future__ import annotations

from src.stage_b.artifact_consumer import ArtifactContractError, PRIMARY_METHODS, validate_logical_unit


def _unit(method: str = "icl_recent") -> dict:
    return {
        "logical_unit_id": "unit-1", "task": "LaMP-2", "method": method, "sample_id": "sample-1",
        "prompt_text_sha256": "p", "token_ids_sha256": "t", "generation_config_sha256": "g",
        "planned_conditions": ["full_kv_strict_backend", "streamingllm_strict_candidate", "h2o_strict_candidate"],
    }


def test_all_frozen_primary_methods_are_recognized():
    assert PRIMARY_METHODS == ("no_profile", "icl_recent", "rag", "proper_style_pag")
    for method in PRIMARY_METHODS:
        assert validate_logical_unit(_unit(method))["method"] == method


def test_forbidden_method_is_rejected():
    try:
        validate_logical_unit(_unit("window_kv"))
    except ArtifactContractError:
        return
    raise AssertionError("forbidden method was accepted")


def test_policy_triplet_must_be_exact():
    row = _unit()
    row["planned_conditions"] = ["full_kv_strict_backend", "h2o_strict_candidate"]
    try:
        validate_logical_unit(row)
    except ArtifactContractError:
        return
    raise AssertionError("incomplete policy triplet was accepted")

"""Manifest-driven Stage B.4 runtime contract validation."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Mapping, Sequence

from src.stage_b3.runtime_artifact_consumer import (
    CONDITION_ORDER,
    EXPECTED_METHODS,
    EXPECTED_POLICIES,
    EXPECTED_TASKS,
    FrozenTokenArtifactTokenizer,
    RuntimeContractError,
    load_logical_artifact,
    plan_resume,
    read_json,
    read_jsonl,
    sha256_file,
    verify_runtime_manifest_seal,
)


PAIRED_FIELDS = (
    "dependency_artifact_id", "dependency_sha256", "prompt_artifact_id", "prompt_text_sha256",
    "token_artifact_id", "token_ids_sha256", "generation_config_sha256", "gold_reference_id",
    "parser_sha256", "metric_sha256", "model_identifier", "tokenizer_identifier",
    "chat_template_sha256",
)


def _policy_error(row: Mapping[str, object]) -> str | None:
    policy = row.get("policy_name")
    if policy not in EXPECTED_POLICIES:
        return f"unknown policy {policy}"
    if row.get("shared_prefill") is not False:
        return "shared prefill is not disabled"
    if policy == EXPECTED_POLICIES[0]:
        if row.get("kv_budget") is not None or row.get("kv_budget_mode") != "full_unbounded":
            return "strict-full budget contract mismatch"
    else:
        if row.get("kv_budget") != 384 or row.get("kv_budget_mode") != "fixed":
            return f"{policy} budget is not fixed at 384"
    if policy == EXPECTED_POLICIES[2] and row.get("prefill_mode") != "paper_style_full_prompt":
        return "H2O prefill mode is not paper_style_full_prompt"
    return None


def validate_runtime_matrix(
    logical_rows: Sequence[Mapping[str, object]],
    condition_rows: Sequence[Mapping[str, object]],
    *,
    expected_logical_count: int | None = None,
) -> dict:
    expected = len(logical_rows) if expected_logical_count is None else expected_logical_count
    if len(logical_rows) != expected or len(condition_rows) != expected * 3:
        raise RuntimeContractError(
            f"manifest dimensions mismatch: logical={len(logical_rows)}/{expected} conditions={len(condition_rows)}/{expected * 3}"
        )
    logical_by_id = {str(row.get("logical_unit_id", "")): row for row in logical_rows}
    if len(logical_by_id) != expected or "" in logical_by_id:
        raise RuntimeContractError("duplicate or empty logical_unit_id")
    execution_keys = [str(row.get("execution_key", "")) for row in condition_rows]
    if len(set(execution_keys)) != len(execution_keys) or "" in execution_keys:
        raise RuntimeContractError("duplicate or empty execution key")
    groups: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in condition_rows:
        logical_id = str(row.get("logical_unit_id", ""))
        if logical_id not in logical_by_id:
            raise RuntimeContractError(f"condition references unknown logical unit: {logical_id}")
        error = _policy_error(row)
        if error:
            raise RuntimeContractError(f"{logical_id}: {error}")
        groups[logical_id].append(row)
    worker_units: Counter[int] = Counter()
    for logical_id, logical in logical_by_id.items():
        if logical.get("task") not in EXPECTED_TASKS or logical.get("method") not in EXPECTED_METHODS:
            raise RuntimeContractError(f"out-of-scope task/method: {logical_id}")
        rows = groups.get(logical_id, [])
        if len(rows) != 3 or {row.get("policy_name") for row in rows} != set(EXPECTED_POLICIES):
            raise RuntimeContractError(f"condition triple incomplete: {logical_id}")
        strict = next(row for row in rows if row.get("policy_name") == EXPECTED_POLICIES[0])
        if any(row.get("strict_full_reference_key") != strict.get("execution_key") for row in rows):
            raise RuntimeContractError(f"strict-full reference mismatch: {logical_id}")
        if any(row.get("worker_id") != logical.get("worker_id") for row in rows):
            raise RuntimeContractError(f"logical unit split across workers: {logical_id}")
        for field in PAIRED_FIELDS:
            values = {str(row.get(field)) for row in rows}
            if len(values) != 1 or str(logical.get(field)) not in values:
                raise RuntimeContractError(f"paired field mismatch: {logical_id} {field}")
        worker_units[int(logical["worker_id"])] += 1
    if set(worker_units) != {0, 1} or sum(worker_units.values()) != expected:
        raise RuntimeContractError(f"worker ownership invalid: {dict(worker_units)}")
    return {
        "status": "PASS",
        "logical_unit_count": expected,
        "condition_row_count": expected * 3,
        "execution_key_count": len(set(execution_keys)),
        "policy_counts": dict(Counter(str(row["policy_name"]) for row in condition_rows)),
        "worker_logical_units": dict(sorted(worker_units.items())),
        "missing_conditions": 0,
        "duplicate_conditions": 0,
        "paired_input_mismatches": 0,
        "strict_full_reference_mismatches": 0,
    }


def dry_run_artifact_consumer(output_root: Path, *, verify_artifacts: bool = True) -> dict:
    contract = read_json(output_root / "runtime_contract/runtime_contract.json")
    logical_rows = read_jsonl(output_root / "runtime_contract/runtime_logical_unit_manifest.jsonl")
    condition_rows = read_jsonl(output_root / "runtime_contract/runtime_condition_manifest.jsonl")
    expected = int(contract["logical_unit_count"])
    matrix = validate_runtime_matrix(logical_rows, condition_rows, expected_logical_count=expected)
    checked = 0
    if verify_artifacts:
        for row in logical_rows:
            load_logical_artifact(row, verify_hashes=True)
            checked += 1
    return {
        **matrix,
        "artifact_consumer_runtime_binding_status": "PASS",
        "artifact_content_hashes_verified": verify_artifacts,
        "artifact_logical_units_checked": checked,
        "dynamic_prompt_rebuild": False,
        "retrieval_rerun": False,
        "icl_reselection": False,
        "profile_relookup": False,
        "retokenization": False,
        "generation_config_mutation": False,
    }


__all__ = [
    "CONDITION_ORDER", "EXPECTED_METHODS", "EXPECTED_POLICIES", "EXPECTED_TASKS",
    "FrozenTokenArtifactTokenizer", "RuntimeContractError", "dry_run_artifact_consumer",
    "load_logical_artifact", "plan_resume", "read_json", "read_jsonl", "sha256_file",
    "validate_runtime_matrix", "verify_runtime_manifest_seal",
]

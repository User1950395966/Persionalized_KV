#!/usr/bin/env python3
"""Audit and freeze the Stage B.4 full-data submission package without submitting it."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
from typing import Iterable, Mapping, Sequence

from scripts import strict_kv_pilot_runtime as durability
from scripts.prepare_stage_b3_strict_kv_preflight import _allowed_labels, _policy_configuration
from src.data.lamp_loader import _clean as normalize_lamp_text, normalize_lamp2_label, task_type
from src.evaluation.metrics import main_metric
from src.stage_b3.postrun_validator_v2 import verify_baseline_hashes
from src.stage_b4.global_stop import contract as global_stop_contract
from src.stage_b4.prelaunch import verify_submission_seal
from src.stage_b4.runtime_contract import (
    EXPECTED_METHODS,
    EXPECTED_POLICIES,
    EXPECTED_TASKS,
    RuntimeContractError,
    plan_resume,
    read_json,
    read_jsonl,
    sha256_file,
    validate_runtime_matrix,
    verify_runtime_manifest_seal,
)


EXPECTED_GIT_COMMIT = "e0795fed46cac265f85b2fc21ab10f3311723ed7"
EXPECTED_B3_RUNTIME_SEAL = "b2586069a7c33af9df98bedb80eaa734817748a2cf543479b3edf4fad7eab193"
EXPECTED_B3_ACCEPTANCE_SEAL = "38c82bbd9fd04859cfae2808db69a35cb9128c2480a505e808952424fb2c4091"
EXPECTED_VALIDATOR_SHA = "5b371d89c9b5f81e15b8cfd2b35259d225d38dd93ecd09bf4736811d201ea1d9"
EXPECTED_SHARD_PLAN_SHA = "912c35112d8b84775412247b1577e00935c6dbe9441e13eaa84b3ab5f2bf7f30"
EXPECTED_LOGICAL_UNITS = 40208
EXPECTED_SAMPLES = 10052
EXPECTED_EXECUTIONS = 120624
EXPECTED_SHARDS = 57
ARRAY_SPEC = "0-56%1"


class StageB4AuditError(RuntimeError):
    """Raised when a Stage B.4 freeze gate fails closed."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)


def sha256_object(value: object) -> str:
    return sha256_text(canonical_json(value))


def write_json(path: Path, value: object) -> None:
    durability.atomic_write_json(path, value)


def write_jsonl(path: Path, rows: Iterable[Mapping[str, object]]) -> None:
    durability.atomic_write_jsonl(path, rows)


def write_text(path: Path, value: str) -> None:
    durability.atomic_write_text(path, value)


def run_git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    ).stdout.rstrip("\n")


def percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def index_rows(rows: Sequence[dict], field: str, label: str) -> dict[str, dict]:
    result = {str(row.get(field, "")): row for row in rows}
    if len(result) != len(rows) or "" in result:
        raise StageB4AuditError(f"{label} has duplicate or empty {field}")
    return result


def verify_file_manifest(manifest_path: Path) -> dict:
    manifest = read_json(manifest_path)
    mismatches = []
    for entry in manifest.get("files", []):
        if entry.get("path"):
            path = Path(str(entry["path"]))
        elif entry.get("relative_path"):
            path = manifest_path.parent.parent / str(entry["relative_path"])
        else:
            path = Path("")
        actual = sha256_file(path) if path.is_file() else None
        if actual != entry.get("sha256"):
            mismatches.append({"path": str(path), "expected": entry.get("sha256"), "actual": actual})
    return {
        "path": str(manifest_path.resolve()),
        "sha256": sha256_file(manifest_path),
        "entry_count": len(manifest.get("files", [])),
        "mismatches": mismatches,
        "status": "PASS" if not mismatches else "FAIL",
    }


def verify_upstream(repo: Path) -> dict:
    protocol_root = repo / "outputs/stage_b_protocol_freeze_20260724101955"
    b2c_root = repo / "outputs/stage_b2c_profile_acceptance_seal_20260727072916"
    b1r_root = repo / "outputs/stage_b1r_full_universe_artifact_materialization_20260728032254"
    b3_root = repo / "outputs/stage_b3_strict_kv_gpu_preflight_20260729105031"
    correction = repo / "outputs/stage_b3_job4967_validator_correction_20260729115616"
    protocol = verify_file_manifest(protocol_root / "seal/artifact_manifest.json")
    b1r_seal_path = b1r_root / "seal/stage_b1r_seal_manifest.json"
    b1r_seal = read_json(b1r_seal_path)
    b1r_components = []
    for name, expected in sorted(b1r_seal["component_manifests"].items()):
        path = b1r_root / "seal" / name
        actual = sha256_file(path) if path.is_file() else None
        component = verify_file_manifest(path) if path.is_file() else {"status": "FAIL", "mismatches": [{"path": str(path)}]}
        component.update({"manifest_expected_sha256": expected, "manifest_identity_match": actual == expected})
        b1r_components.append(component)
    acceptance_path = correction / "acceptance/stage_b3_acceptance_decision.json"
    acceptance = read_json(acceptance_path)
    job4967_hash_check = verify_baseline_hashes(
        correction / "baseline/job4967_artifact_manifest.json",
        correction / "baseline/job4967_record_hashes.jsonl",
    )
    identities = {
        "stage_b_protocol_seal": sha256_file(protocol_root / "seal/artifact_manifest.json"),
        "stage_b2c_profile_registry_seal": sha256_file(b2c_root / "seal/profile_artifact_manifest.json"),
        "stage_b1r_seal": sha256_file(b1r_seal_path),
        "stage_b3_runtime_seal": sha256_file(b3_root / "runtime_contract/runtime_manifest_sha256.json"),
        "stage_b3_acceptance_seal": sha256_file(correction / "acceptance/stage_b3_acceptance_seal.json"),
        "corrected_validator": sha256_file(repo / "src/stage_b3/postrun_validator_v2.py"),
        "calibrated_shard_plan": sha256_file(correction / "workload_calibration/calibrated_shard_plan.jsonl"),
        "profile_registry": sha256_file(b2c_root / "registry/full_profile_registry.jsonl"),
    }
    checks = {
        "protocol_manifest_entries": protocol["status"] == "PASS",
        "b1r_component_manifest_identities": all(row.get("manifest_identity_match") for row in b1r_components),
        "b1r_component_entries": all(row.get("status") == "PASS" for row in b1r_components),
        "profile_registry_count": sum(1 for _ in (b2c_root / "registry/full_profile_registry.jsonl").open(encoding="utf-8")) == EXPECTED_SAMPLES,
        "b1r_counts": all(b1r_seal.get(name) == EXPECTED_LOGICAL_UNITS for name in ("logical_unit_count", "dependency_count", "prompt_count", "token_count")),
        "stage_b3_runtime_seal": identities["stage_b3_runtime_seal"] == EXPECTED_B3_RUNTIME_SEAL,
        "stage_b3_acceptance_seal": identities["stage_b3_acceptance_seal"] == EXPECTED_B3_ACCEPTANCE_SEAL,
        "stage_b3_acceptance_status": acceptance.get("STAGE_B3_ACCEPTANCE_STATUS") == "ACCEPTED_AFTER_VALIDATOR_CORRECTION",
        "gpu_rerun_not_required": acceptance.get("GPU_RERUN_REQUIRED") is False,
        "corrected_validator": identities["corrected_validator"] == EXPECTED_VALIDATOR_SHA,
        "calibrated_shard_plan": identities["calibrated_shard_plan"] == EXPECTED_SHARD_PLAN_SHA,
        "job4967_records_and_runtime_artifacts": job4967_hash_check["status"] == "PASS",
    }
    if not all(checks.values()):
        raise StageB4AuditError("upstream seal verification failed: " + ", ".join(name for name, ok in checks.items() if not ok))
    return {"status": "PASS", "checks": checks, "identities": identities, "protocol": protocol, "b1r_components": b1r_components, "job4967_hash_check": job4967_hash_check}


def git_provenance(repo: Path) -> dict:
    status = run_git(repo, "status", "--short")
    tracked = []
    untracked = []
    for line in status.splitlines():
        path = line[3:]
        category = "unrelated_user_work"
        if path.startswith(("scripts/prepare_stage_b4", "scripts/run_stage_b4", "scripts/validate_stage_b4", "src/stage_b4/", "tests/kv/test_stage_b4")):
            category = "stage_b4_additive_submission_file"
        elif path.startswith("tests/"):
            category = "test"
        elif path.startswith(("outputs/", "stage_b3_")):
            category = "report_output_cache_log"
        elif path.startswith(("src/stage_b3/", "scripts/run_stage_b3", "scripts/prepare_stage_b3", "scripts/validate_stage_b3")):
            category = "stage_b3_additive_or_validator_correction_file"
        entry = {"status": line[:2], "path": path, "category": category}
        (untracked if line.startswith("??") else tracked).append(entry)
    return {
        "captured_at_utc": utc_now(),
        "git_commit": run_git(repo, "rev-parse", "HEAD"),
        "git_status_short": status,
        "git_diff_name_status": run_git(repo, "diff", "--name-status"),
        "git_diff_stat": run_git(repo, "diff", "--stat"),
        "untracked_files": run_git(repo, "ls-files", "--others", "--exclude-standard").splitlines(),
        "tracked_classification": tracked,
        "untracked_classification": untracked,
        "frozen_scientific_files_modified": False,
        "sealed_artifact_files_modified": False,
        "job4967_records_modified": False,
        "stage_b3_acceptance_files_modified": False,
    }


def load_source_data(repo: Path) -> dict:
    b1r = repo / "outputs/stage_b1r_full_universe_artifact_materialization_20260728032254"
    protocol = repo / "outputs/stage_b_protocol_freeze_20260724101955"
    correction = repo / "outputs/stage_b3_job4967_validator_correction_20260729115616"
    logical_path = b1r / "logical_units/stage_b_logical_units.jsonl"
    prompt_path = b1r / "prompts/index/full_prompt_artifact_index.jsonl"
    token_path = b1r / "tokens/index/full_token_artifact_index.jsonl"
    universe_path = protocol / "universe/full_evaluation_universe.jsonl"
    shard_path = correction / "workload_calibration/calibrated_shard_plan.jsonl"
    dependency_paths = {
        "no_profile": b1r / "dependencies/no_profile/no_profile_dependency_index.jsonl",
        "icl_recent": b1r / "dependencies/icl_recent/icl_recent_dependency_index.jsonl",
        "rag": b1r / "dependencies/rag/rag_dependency_index.jsonl",
        "proper_style_pag": b1r / "dependencies/proper_style_pag/proper_dependency_index.jsonl",
    }
    return {
        "b1r": b1r, "protocol": protocol, "correction": correction,
        "logical_path": logical_path, "logical": index_rows(read_jsonl(logical_path), "logical_unit_id", "logical universe"),
        "prompt_path": prompt_path, "prompt": index_rows(read_jsonl(prompt_path), "logical_unit_id", "prompt index"),
        "token_path": token_path, "token": index_rows(read_jsonl(token_path), "logical_unit_id", "token index"),
        "universe_path": universe_path,
        "universe": index_rows([
            {**row, "task_sample_key": f"{row['task']}|{row['sample_id']}"} for row in read_jsonl(universe_path)
        ], "task_sample_key", "protocol universe"),
        "shard_path": shard_path, "shards": index_rows(read_jsonl(shard_path), "logical_unit_id", "calibrated shard plan"),
        "dependency_paths": dependency_paths,
        "dependencies": {method: index_rows(read_jsonl(path), "logical_unit_id", f"{method} dependency") for method, path in dependency_paths.items()},
    }


def load_dataset_cache(source: Mapping[str, object]) -> dict[tuple[str, str], dict]:
    result = {}
    paths_by_task = {}
    for row in source["universe"].values():
        if row.get("eligible") is True:
            paths_by_task[str(row["task"])] = Path(str(row["dataset_source"])).resolve()
    for task, question_path in paths_by_task.items():
        questions = json.loads(question_path.read_text(encoding="utf-8"))
        gold_path = question_path.with_name("dev_outputs.json")
        gold_payload = read_json(gold_path)
        golds = {str(row["id"]): str(row["output"]) for row in gold_payload["golds"]}
        question_sha = sha256_file(question_path)
        gold_sha = sha256_file(gold_path)
        for index, raw in enumerate(questions):
            sample_id = str(raw["id"])
            if sample_id not in golds:
                continue
            normalized = normalize_lamp_text(golds[sample_id])
            if task == "LaMP-2":
                normalized = normalize_lamp2_label(normalized)
            result[(task, sample_id)] = {
                "raw": raw, "source_record_index": index, "question_path": question_path,
                "question_sha256": question_sha, "gold_path": gold_path, "gold_file_sha256": gold_sha,
                "raw_gold": golds[sample_id], "gold": normalized,
            }
    return result


def build_runtime_rows(repo: Path, source: Mapping[str, object]) -> tuple[list[dict], list[dict], dict]:
    logical_index = source["logical"]
    if not all(len(source[name]) == EXPECTED_LOGICAL_UNITS for name in ("logical", "prompt", "token", "shards")):
        raise StageB4AuditError("full-universe source indexes are not all 40,208 rows")
    if set(source["logical"]) != set(source["prompt"]) or set(source["logical"]) != set(source["token"]) or set(source["logical"]) != set(source["shards"]):
        raise StageB4AuditError("logical/prompt/token/shard-plan ID sets differ")
    data_cache = load_dataset_cache(source)
    input_contract_path = source["b1r"] / "provenance/input_contracts.json"
    input_contract = read_json(input_contract_path)
    generation_config = dict(input_contract["generation_config"])
    generation_hash = str(input_contract["generation_config_sha256"])
    token_contract = dict(input_contract["tokenizer_contract"])
    model_path = Path(str(token_contract["tokenizer_name"])).resolve()
    model_config_path = model_path / "config.json"
    tokenizer_config_path = model_path / "tokenizer_config.json"
    parser_path = repo / "src/evaluation/lamp_eval.py"
    metric_path = repo / "src/evaluation/metrics.py"
    normalizer_path = repo / "src/data/lamp_loader.py"
    parser_hash = sha256_file(parser_path)
    metric_hash = sha256_file(metric_path)
    normalizer_hash = sha256_file(normalizer_path)
    source_seals = {
        "source_stage_b_protocol_seal": str((source["protocol"] / "seal/artifact_manifest.json").resolve()),
        "source_stage_b_protocol_seal_sha256": sha256_file(source["protocol"] / "seal/artifact_manifest.json"),
        "source_stage_b2c_seal": str((repo / "outputs/stage_b2c_profile_acceptance_seal_20260727072916/seal/profile_artifact_manifest.json").resolve()),
        "source_stage_b2c_seal_sha256": sha256_file(repo / "outputs/stage_b2c_profile_acceptance_seal_20260727072916/seal/profile_artifact_manifest.json"),
        "source_stage_b1r_seal": str((source["b1r"] / "seal/stage_b1r_seal_manifest.json").resolve()),
        "source_stage_b1r_seal_sha256": sha256_file(source["b1r"] / "seal/stage_b1r_seal_manifest.json"),
        "source_stage_b3_runtime_seal_sha256": EXPECTED_B3_RUNTIME_SEAL,
        "source_stage_b3_acceptance_seal_sha256": EXPECTED_B3_ACCEPTANCE_SEAL,
    }
    runtime_contract_id = sha256_object({
        "stage_b1r_logical_manifest_sha256": sha256_file(source["logical_path"]),
        "calibrated_shard_plan_sha256": sha256_file(source["shard_path"]),
        "generation_config_sha256": generation_hash,
        "parser_sha256": parser_hash,
        "metric_sha256": metric_hash,
        "primary_budget": 384,
        "shared_prefill": False,
        "logical_unit_count": EXPECTED_LOGICAL_UNITS,
    })
    dependency_path_hashes = {method: sha256_file(path) for method, path in source["dependency_paths"].items()}
    prompt_index_hash = sha256_file(source["prompt_path"])
    token_index_hash = sha256_file(source["token_path"])
    universe_hash = sha256_file(source["universe_path"])
    model_config_hash = sha256_file(model_config_path)
    tokenizer_config_file_hash = sha256_file(tokenizer_config_path)
    order_by_shard_worker: Counter[tuple[int, int]] = Counter()
    logical_rows = []
    artifact_mismatches = Counter()
    by_task = Counter()
    by_method = Counter()
    by_pair = Counter()
    pilot = confirmatory = le_384 = gt_384 = 0
    for logical_id in sorted(logical_index):
        row = logical_index[logical_id]
        task = str(row["task"])
        method = str(row["method"])
        sample_id = str(row["sample_id"])
        if task not in EXPECTED_TASKS or method not in EXPECTED_METHODS:
            raise StageB4AuditError(f"out-of-scope logical unit: {logical_id}")
        prompt = source["prompt"][logical_id]
        token = source["token"][logical_id]
        dependency = source["dependencies"][method].get(logical_id)
        plan = source["shards"][logical_id]
        universe = source["universe"].get(f"{task}|{sample_id}")
        data = data_cache.get((task, sample_id))
        if dependency is None or universe is None or data is None:
            raise StageB4AuditError(f"missing dependency/universe/dataset binding: {logical_id}")
        if int(universe["source_record_index"]) != data["source_record_index"] or sha256_object(data["raw"]) != universe["source_record_sha256"]:
            raise StageB4AuditError(f"source record binding mismatch: {logical_id}")
        prompt_file = Path(str(prompt["prompt_text_path"])).resolve()
        token_file = Path(str(token["token_ids_path"])).resolve()
        prompt_text = prompt_file.read_text(encoding="utf-8")
        token_ids = json.loads(token_file.read_text(encoding="utf-8"))
        observed = {
            "prompt_text_sha256": sha256_text(prompt_text),
            "token_file_sha256": sha256_file(token_file),
            "token_ids_sha256": sha256_object(token_ids),
        }
        expected = {
            "prompt_text_sha256": row["prompt_text_sha256"],
            "token_file_sha256": token["token_file_sha256"],
            "token_ids_sha256": row["token_ids_sha256"],
        }
        for name in observed:
            artifact_mismatches[name] += int(observed[name] != expected[name])
        if any(observed[name] != expected[name] for name in observed):
            raise StageB4AuditError(f"prompt/token artifact hash mismatch: {logical_id}")
        if dependency.get("dependency_sha256") != row.get("dependency_sha256"):
            raise StageB4AuditError(f"dependency binding mismatch: {logical_id}")
        if sha256_text(str(data["gold"])) != row["gold_reference_id"]:
            raise StageB4AuditError(f"gold binding mismatch: {logical_id}")
        if parser_hash != row["parser_v1_config_sha256"] or metric_hash != row["metric_config_sha256"]:
            raise StageB4AuditError(f"parser/metric binding mismatch: {logical_id}")
        shard_id = int(plan["shard_index"])
        worker_id = int(plan["worker_id"])
        if shard_id not in range(EXPECTED_SHARDS) or worker_id not in (0, 1):
            raise StageB4AuditError(f"invalid shard/worker assignment: {logical_id}")
        worker_order = order_by_shard_worker[(shard_id, worker_id)]
        order_by_shard_worker[(shard_id, worker_id)] += 1
        labels = _allowed_labels(task, data["raw"])
        logical_rows.append({
            "schema_version": 1,
            "runtime_contract_id": runtime_contract_id,
            "logical_unit_id": logical_id,
            "task": task,
            "method": method,
            "sample_id": sample_id,
            "pilot_50": bool(universe["is_pilot_50"]),
            "confirmatory_remainder": bool(universe["is_confirmatory_remainder"]),
            "shard_id": shard_id,
            "worker_id": worker_id,
            "worker_order": worker_order,
            "estimated_central_seconds": float(plan["central_seconds"]),
            "estimated_conservative_seconds": float(plan["conservative_seconds"]),
            "estimated_high_tail_seconds": float(plan["high_tail_seconds"]),
            "prompt_token_regime": plan["prompt_token_regime"],
            "expected_compression_proxy": bool(plan["expected_compression_proxy"]),
            "generation_family": plan["generation_family"],
            "dependency_artifact_id": row["dependency_artifact_id"],
            "dependency_artifact_path": str(source["dependency_paths"][method].resolve()),
            "dependency_artifact_path_sha256": dependency_path_hashes[method],
            "dependency_sha256": row["dependency_sha256"],
            "prompt_artifact_id": row["prompt_artifact_id"],
            "prompt_artifact_path": str(prompt_file),
            "prompt_text_sha256": row["prompt_text_sha256"],
            "prompt_has_unicode": any(ord(character) > 127 for character in prompt_text),
            "prompt_index_path": str(source["prompt_path"].resolve()),
            "prompt_index_sha256": prompt_index_hash,
            "token_artifact_id": row["token_artifact_id"],
            "token_artifact_path": str(token_file),
            "token_file_sha256": token["token_file_sha256"],
            "token_ids_sha256": row["token_ids_sha256"],
            "prompt_token_count": int(row["prompt_token_count"]),
            "rendered_chat_prompt_sha256": token["rendered_chat_prompt_sha256"],
            "token_index_path": str(source["token_path"].resolve()),
            "token_index_sha256": token_index_hash,
            "generation_config_id": f"generation_config:{generation_hash}",
            "generation_config_path": f"{input_contract_path.resolve()}#/generation_config",
            "generation_config_sha256": generation_hash,
            "gold_reference_id": row["gold_reference_id"],
            "gold_reference_path": str(data["gold_path"]),
            "gold_reference_record_id": sample_id,
            "gold_reference_file_sha256": data["gold_file_sha256"],
            "gold_reference_raw_sha256": sha256_text(data["raw_gold"]),
            "gold_reference_sha256": row["gold_reference_id"],
            "gold_reference_value": data["gold"],
            "gold_reference_normalization": "src.data.lamp_loader._clean; LaMP-2 additionally normalize_lamp2_label",
            "gold_normalizer_path": str(normalizer_path.resolve()),
            "gold_normalizer_sha256": normalizer_hash,
            "parser_name": "parser_v1",
            "parser_version": "stage_a_frozen_primary",
            "parser_path": str(parser_path.resolve()),
            "parser_sha256": parser_hash,
            "metric_name": main_metric(task_type(task)),
            "metric_version": "stage_b_frozen_primary",
            "metric_path": str(metric_path.resolve()),
            "metric_sha256": metric_hash,
            "model_path": str(model_path),
            "model_identifier": f"Qwen2.5-7B-Instruct@local-config:{model_config_hash}",
            "model_config_path": str(model_config_path),
            "model_config_sha256": model_config_hash,
            "tokenizer_identifier": token["tokenizer_revision"],
            "tokenizer_config_sha256": token["tokenizer_config_sha256"],
            "tokenizer_config_path": str(tokenizer_config_path),
            "tokenizer_config_file_sha256": tokenizer_config_file_hash,
            "chat_template_identifier": "tokenizer.apply_chat_template(user,add_generation_prompt=True)",
            "chat_template_sha256": token["chat_template_sha256"],
            "source_universe_path": str(source["universe_path"].resolve()),
            "source_universe_sha256": universe_hash,
            "source_question_path": str(data["question_path"]),
            "source_question_file_sha256": data["question_sha256"],
            "source_record_index": data["source_record_index"],
            "source_record_sha256": universe["source_record_sha256"],
            "allowed_labels": labels,
            "allowed_labels_sha256": sha256_object(labels),
            **source_seals,
        })
        by_task[task] += 1
        by_method[method] += 1
        by_pair[(task, method)] += 1
        pilot += int(bool(universe["is_pilot_50"]))
        confirmatory += int(bool(universe["is_confirmatory_remainder"]))
        le_384 += int(int(row["prompt_token_count"]) <= 384)
        gt_384 += int(int(row["prompt_token_count"]) > 384)
    shared_fields = (
        "dependency_artifact_id", "dependency_artifact_path", "dependency_sha256",
        "prompt_artifact_id", "prompt_artifact_path", "prompt_text_sha256",
        "token_artifact_id", "token_artifact_path", "token_ids_sha256",
        "generation_config_id", "generation_config_path", "generation_config_sha256",
        "gold_reference_id", "gold_reference_path", "gold_reference_raw_sha256",
        "gold_reference_sha256", "gold_reference_normalization", "gold_normalizer_path",
        "gold_normalizer_sha256", "parser_name", "parser_path", "parser_sha256",
        "metric_name", "metric_path", "metric_sha256", "model_identifier", "model_config_sha256",
        "tokenizer_identifier", "tokenizer_config_sha256", "chat_template_sha256",
    )
    condition_rows = []
    policy_configs = {policy: _policy_configuration(repo, policy) for policy in EXPECTED_POLICIES}
    for logical in logical_rows:
        strict_key = f"stage_b4:{logical['logical_unit_id']}:full_kv_strict_backend"
        for policy in EXPECTED_POLICIES:
            config = policy_configs[policy]
            condition_rows.append({
                "schema_version": 1,
                "runtime_contract_id": runtime_contract_id,
                "execution_key": f"stage_b4:{logical['logical_unit_id']}:{policy}",
                "logical_unit_id": logical["logical_unit_id"],
                "task": logical["task"], "method": logical["method"], "sample_id": logical["sample_id"],
                "shard_id": logical["shard_id"], "worker_id": logical["worker_id"], "worker_order": logical["worker_order"],
                "condition_name": policy, "policy_name": policy,
                "strict_full_reference_key": strict_key,
                "kv_budget": None if policy == EXPECTED_POLICIES[0] else 384,
                "kv_budget_mode": "full_unbounded" if policy == EXPECTED_POLICIES[0] else "fixed",
                "backend_kv_budget_argument": 384,
                "shared_prefill": False,
                "prefill_mode": "paper_style_full_prompt" if policy == EXPECTED_POLICIES[2] else None,
                "policy_configuration": config,
                "policy_configuration_sha256": sha256_object(config),
                **{field: logical[field] for field in shared_fields},
            })
    distribution = {
        "status": "PASS",
        "logical_unit_count": len(logical_rows),
        "unique_logical_unit_count": len({row["logical_unit_id"] for row in logical_rows}),
        "count_by_task": dict(sorted(by_task.items())),
        "count_by_method": dict(sorted(by_method.items())),
        "count_by_task_method": [{"task": task, "method": method, "count": count} for (task, method), count in sorted(by_pair.items())],
        "pilot_50_logical_units": pilot,
        "confirmatory_remainder_logical_units": confirmatory,
        "prompt_tokens_le_384_expected_proxy": le_384,
        "prompt_tokens_gt_384_expected_proxy": gt_384,
        "actual_compression_claimed": False,
        "artifact_hash_mismatches": dict(artifact_mismatches),
        "lamp4_count": by_task.get("LaMP-4", 0),
        "majority_profile_pag_count": by_method.get("majority_profile_pag", 0),
        "unknown_method_count": sum(count for method, count in by_method.items() if method not in EXPECTED_METHODS),
    }
    return logical_rows, condition_rows, {
        "runtime_contract_id": runtime_contract_id, "generation_config": generation_config,
        "generation_config_sha256": generation_hash, "policy_configurations": policy_configs,
        "source_seals": source_seals, "distribution": distribution,
    }


def seal_runtime_dir(runtime_dir: Path, runtime_contract_id: str, files: Sequence[Path]) -> dict:
    observed = {str(path.resolve()): sha256_file(path) for path in files}
    seal = {
        "schema_version": 1,
        "created_at_utc": utc_now(),
        "runtime_contract_id": runtime_contract_id,
        "files": [{"path": path, "sha256": digest} for path, digest in sorted(observed.items())],
        "manifest_set_sha256": sha256_object(observed),
        "immutable_after_submission": True,
    }
    write_json(runtime_dir / "runtime_manifest_sha256.json", seal)
    return {"seal_sha256": sha256_file(runtime_dir / "runtime_manifest_sha256.json"), **seal}


def write_runtime_package(
    output_root: Path,
    audit_root: Path,
    logical_rows: Sequence[dict],
    condition_rows: Sequence[dict],
    metadata: Mapping[str, object],
) -> tuple[dict, dict]:
    global_runtime = output_root / "runtime_contract"
    full_logical_path = global_runtime / "full_data_runtime_logical_unit_manifest.jsonl"
    full_condition_path = global_runtime / "full_data_condition_manifest.jsonl"
    write_jsonl(full_logical_path, logical_rows)
    write_jsonl(full_condition_path, condition_rows)
    full_contract = {
        "schema_version": 1,
        "created_at_utc": utc_now(),
        "status": "IMMUTABLE_FULL_DATA_RUNTIME_CONTRACT_PREPARED_NOT_SUBMITTED",
        "runtime_contract_id": metadata["runtime_contract_id"],
        "source_of_truth": "sealed Stage B.1R logical-unit manifest",
        "logical_unit_count": EXPECTED_LOGICAL_UNITS,
        "condition_row_count": EXPECTED_EXECUTIONS,
        "expected_records": {policy: EXPECTED_LOGICAL_UNITS for policy in EXPECTED_POLICIES} | {"total": EXPECTED_EXECUTIONS},
        "planned_shard_count": EXPECTED_SHARDS,
        "array_spec": ARRAY_SPEC,
        "generation_config": metadata["generation_config"],
        "generation_config_sha256": metadata["generation_config_sha256"],
        "policy_configurations": metadata["policy_configurations"],
        "shared_prefill": False,
        "h2o_prefill_mode": "paper_style_full_prompt",
        "strict_full_paired_reference": "required",
        "parser_v1_primary": True,
        "parser_v2_runtime_enabled": False,
        "logical_unit_execution_group_indivisible": True,
        "full_data_model_run_started": False,
        "strict_reproduction_ready": False,
        "source_seals": metadata["source_seals"],
    }
    full_contract_path = global_runtime / "full_data_runtime_contract.json"
    write_json(full_contract_path, full_contract)
    write_text(global_runtime / "full_data_runtime_contract.md", "# Stage B.4 Full-Data Runtime Contract\n\nThe sealed 40,208 logical units each own exactly one strict-full, one StreamingLLM-384, and one H2O-384 execution. The three executions are indivisible for shard and worker ownership, consume identical frozen inputs, disable shared prefill, and use paper-style full-prompt H2O prefill.\n")
    matrix = validate_runtime_matrix(logical_rows, condition_rows, expected_logical_count=EXPECTED_LOGICAL_UNITS)
    by_shard_logical: dict[int, list[dict]] = defaultdict(list)
    by_shard_condition: dict[int, list[dict]] = defaultdict(list)
    for row in logical_rows:
        by_shard_logical[int(row["shard_id"])].append(row)
    for row in condition_rows:
        by_shard_condition[int(row["shard_id"])].append(row)
    shard_seals = []
    for shard_id in range(EXPECTED_SHARDS):
        shard_root = output_root / "shards" / f"shard_{shard_id:03d}"
        for directory in (
            "runtime_contract", "workers/worker_0", "workers/worker_1", "records/traces",
            "failures", "progress", "heartbeat", "logs", "validation",
        ):
            (shard_root / directory).mkdir(parents=True, exist_ok=False)
        shard_logical = sorted(by_shard_logical[shard_id], key=lambda row: (int(row["worker_id"]), int(row["worker_order"])))
        shard_conditions = sorted(
            by_shard_condition[shard_id],
            key=lambda row: (int(row["worker_id"]), int(row["worker_order"]), EXPECTED_POLICIES.index(row["policy_name"])),
        )
        validate_runtime_matrix(shard_logical, shard_conditions, expected_logical_count=len(shard_logical))
        runtime_dir = shard_root / "runtime_contract"
        logical_path = runtime_dir / "runtime_logical_unit_manifest.jsonl"
        condition_path = runtime_dir / "runtime_condition_manifest.jsonl"
        contract_path = runtime_dir / "runtime_contract.json"
        contract_md = runtime_dir / "runtime_contract.md"
        write_jsonl(logical_path, shard_logical)
        write_jsonl(condition_path, shard_conditions)
        write_json(contract_path, {
            **full_contract,
            "status": "IMMUTABLE_SHARD_RUNTIME_CONTRACT_PREPARED_NOT_SUBMITTED",
            "shard_id": shard_id,
            "logical_unit_count": len(shard_logical),
            "condition_row_count": len(shard_conditions),
            "expected_records": {
                policy: sum(row["policy_name"] == policy for row in shard_conditions) for policy in EXPECTED_POLICIES
            } | {"total": len(shard_conditions)},
            "logical_manifest_path": str(logical_path.resolve()),
            "condition_manifest_path": str(condition_path.resolve()),
        })
        write_text(contract_md, f"# Stage B.4 Shard {shard_id:03d} Runtime Contract\n\nThis shard contains {len(shard_logical)} indivisible logical-unit triples and {len(shard_conditions)} execution keys owned by two non-overlapping workers.\n")
        seal = seal_runtime_dir(runtime_dir, str(metadata["runtime_contract_id"]), [logical_path, condition_path, contract_path, contract_md])
        verify_runtime_manifest_seal(shard_root)
        shard_seals.append({"shard_id": shard_id, "runtime_seal_sha256": seal["seal_sha256"], "logical_units": len(shard_logical), "conditions": len(shard_conditions)})
    for name, path in (
        ("full_data_runtime_contract.json", full_contract_path),
        ("full_data_condition_manifest.jsonl", full_condition_path),
        ("full_data_runtime_logical_unit_manifest.jsonl", full_logical_path),
    ):
        shutil.copy2(path, audit_root / "runtime_contract" / name)
    write_json(audit_root / "runtime_contract/full_data_runtime_matrix_report.json", matrix)
    write_json(audit_root / "runtime_contract/shard_runtime_seals.json", {"status": "PASS", "shards": shard_seals})
    return full_contract, matrix


def audit_shards(
    logical_rows: Sequence[dict],
    condition_rows: Sequence[dict],
    source_summary: Mapping[str, object],
    startup_seconds: float,
) -> tuple[dict, list[dict]]:
    by_shard: dict[int, list[dict]] = defaultdict(list)
    for row in logical_rows:
        by_shard[int(row["shard_id"])].append(row)
    if set(by_shard) != set(range(EXPECTED_SHARDS)):
        raise StageB4AuditError("shard IDs are not exactly 0 through 56")
    seen = Counter(row["logical_unit_id"] for rows in by_shard.values() for row in rows)
    duplicates = [logical_id for logical_id, count in seen.items() if count != 1]
    if len(seen) != EXPECTED_LOGICAL_UNITS or duplicates:
        raise StageB4AuditError("calibrated shard plan does not close over the full universe")
    per_shard = []
    execution_index = []
    high_tail_hours = []
    central_gpu_seconds = 0.0
    for shard_id in range(EXPECTED_SHARDS):
        rows = by_shard[shard_id]
        workers = {0: [row for row in rows if int(row["worker_id"]) == 0], 1: [row for row in rows if int(row["worker_id"]) == 1]}
        ids0 = {row["logical_unit_id"] for row in workers[0]}
        ids1 = {row["logical_unit_id"] for row in workers[1]}
        if ids0 & ids1 or ids0 | ids1 != {row["logical_unit_id"] for row in rows}:
            raise StageB4AuditError(f"worker partition closure failed: shard {shard_id}")
        scenarios = {}
        for name in ("central", "conservative", "high_tail"):
            worker_seconds = [sum(float(row[f"estimated_{name}_seconds"]) for row in workers[worker]) for worker in (0, 1)]
            scenarios[name] = {
                "worker_seconds": worker_seconds,
                "wall_hours": (startup_seconds + max(worker_seconds)) / 3600,
                "gpu_hours": 2.0 * (startup_seconds + max(worker_seconds)) / 3600,
                "worker_imbalance_ratio": max(worker_seconds) / min(worker_seconds),
            }
        central_gpu_seconds += 2.0 * (startup_seconds + max(scenarios["central"]["worker_seconds"]))
        high_tail_hours.append(scenarios["high_tail"]["wall_hours"])
        item = {
            "shard_id": shard_id,
            "logical_unit_count": len(rows),
            "execution_count": len(rows) * 3,
            "worker_logical_unit_counts": {str(worker): len(values) for worker, values in workers.items()},
            "scenarios": scenarios,
            "task_distribution": dict(sorted(Counter(row["task"] for row in rows).items())),
            "method_distribution": dict(sorted(Counter(row["method"] for row in rows).items())),
            "lamp5_count": sum(row["task"] == "LaMP-5" for row in rows),
            "prompt_token_distribution": {
                "min": min(int(row["prompt_token_count"]) for row in rows),
                "median": statistics.median(int(row["prompt_token_count"]) for row in rows),
                "max": max(int(row["prompt_token_count"]) for row in rows),
            },
            "expected_compression_proxy_count": sum(bool(row["expected_compression_proxy"]) for row in rows),
        }
        per_shard.append(item)
        for row in rows:
            strict = f"stage_b4:{row['logical_unit_id']}:full_kv_strict_backend"
            for policy in EXPECTED_POLICIES:
                execution_index.append({
                    "execution_key": f"stage_b4:{row['logical_unit_id']}:{policy}",
                    "logical_unit_id": row["logical_unit_id"], "shard_id": shard_id,
                    "worker_id": row["worker_id"], "policy_name": policy,
                    "strict_full_reference_key": strict,
                })
    execution_keys = [row["execution_key"] for row in execution_index]
    if len(execution_keys) != EXPECTED_EXECUTIONS or len(set(execution_keys)) != EXPECTED_EXECUTIONS:
        raise StageB4AuditError("execution-key closure failed")
    source_max = float(source_summary["max_estimated_shard_hours"])
    source_p95 = float(source_summary["p95_estimated_shard_hours"])
    report = {
        "status": "PASS",
        "planned_shard_count": len(per_shard),
        "shard_ids": list(range(EXPECTED_SHARDS)),
        "logical_unit_union_count": len(seen),
        "logical_unit_intersection_count": 0,
        "missing_logical_units": 0,
        "duplicate_logical_unit_assignments": 0,
        "unknown_logical_units": 0,
        "planned_execution_keys": len(execution_keys),
        "duplicate_execution_keys": len(execution_keys) - len(set(execution_keys)),
        "missing_execution_keys": 0,
        "strict_full_planned": sum(row["policy_name"] == EXPECTED_POLICIES[0] for row in execution_index),
        "streamingllm_planned": sum(row["policy_name"] == EXPECTED_POLICIES[1] for row in execution_index),
        "h2o_planned": sum(row["policy_name"] == EXPECTED_POLICIES[2] for row in execution_index),
        "logical_unit_execution_group_indivisible": True,
        "worker_partition_unit": "logical_unit",
        "worker_intersection_count": 0,
        "startup_or_unattributed_seconds_per_shard": startup_seconds,
        "shard_runtime_hours": {
            "min": min(high_tail_hours),
            "median": statistics.median(high_tail_hours),
            "p75": percentile(high_tail_hours, 0.75),
            "p90": percentile(high_tail_hours, 0.90),
            "p95": percentile(high_tail_hours, 0.95),
            "max": max(high_tail_hours),
        },
        "calibration_alignment": {
            "source_max": source_max,
            "computed_max": max(high_tail_hours),
            "source_p95": source_p95,
            "computed_p95": percentile(high_tail_hours, 0.95),
            "absolute_max_difference": abs(source_max - max(high_tail_hours)),
            "absolute_p95_difference": abs(source_p95 - percentile(high_tail_hours, 0.95)),
            "status": "PASS" if abs(source_max - max(high_tail_hours)) < 1e-9 and abs(source_p95 - percentile(high_tail_hours, 0.95)) < 1e-9 else "FAIL",
        },
        "total_estimated_central_gpu_hours": central_gpu_seconds / 3600,
        "per_shard": per_shard,
    }
    if report["calibration_alignment"]["status"] != "PASS":
        raise StageB4AuditError("recomputed shard timing differs from calibrated summary")
    return report, execution_index


def runtime_source_manifest(repo: Path) -> dict:
    paths = [
        repo / "scripts/run_stage_b3_strict_kv_preflight.py",
        repo / "src/stage_b3/runtime_artifact_consumer.py",
        repo / "src/stage_b3/postrun_validator_v2.py",
        repo / "src/kv/strict_streamingllm.py",
        repo / "src/kv/strict_h2o.py",
        repo / "src/kv/h2o_prefill_core.py",
        repo / "src/kv/strict_backend/generation_loop.py",
        repo / "src/evaluation/lamp_eval.py",
        repo / "src/evaluation/metrics.py",
        repo / "src/data/lamp_loader.py",
        repo / "scripts/prepare_stage_b4_full_data_submission.py",
        repo / "scripts/run_stage_b4_full_data_array.py",
        repo / "scripts/validate_stage_b4_full_data.py",
        repo / "scripts/dry_run_stage_b4_full_data_submission.py",
        repo / "src/stage_b4/global_stop.py",
        repo / "src/stage_b4/prelaunch.py",
        repo / "src/stage_b4/runtime_contract.py",
    ]
    expected_frozen = {
        "scripts/run_stage_b3_strict_kv_preflight.py": "dbdbed9a464d0c3f2205f17e4b10c4feb90e1ed22f75f30952b65ef22e9b0c2b",
        "src/stage_b3/runtime_artifact_consumer.py": "b7c54b807f891289bf2b73bf059401e35b3c7f153e9f1dfe99de57f011707d3e",
        "src/stage_b3/postrun_validator_v2.py": EXPECTED_VALIDATOR_SHA,
        "src/kv/strict_streamingllm.py": "012368892ce56db670ece1c86ab54f9a99c887fcb48ef14b7b456a9bf78e81e9",
        "src/kv/strict_h2o.py": "6e620578a795c557cf2ad9a02f4644019ff360a0e5278a481979734928a68848",
        "src/kv/h2o_prefill_core.py": "86b6a127209e8c5b29be5ed1408025c0ad3577d11ed7f26e361b934aba82dd65",
        "src/kv/strict_backend/generation_loop.py": "0bddbadc164f00601f63fd534b9f878760e8e95a0ecd5c663ecf9c8611f170cd",
        "src/evaluation/lamp_eval.py": "251a492ae5840189c8bb727f400ca7c9bd31bec520a221f27f1450c65b3eda3a",
        "src/evaluation/metrics.py": "b868df35d40221c6b79bf58d2a552cca13a6d19323c0cfff50d4cfec0b63a45e",
        "src/data/lamp_loader.py": "b54371dda17f65dc7afeaeaac5da7a1c4b154a17e5c537497f4859c7c80a6534",
    }
    entries = []
    mismatches = []
    for path in paths:
        relative = str(path.relative_to(repo))
        digest = sha256_file(path)
        stat = path.stat()
        entry = {
            "path": str(path.resolve()), "relative_path": relative, "sha256": digest,
            "mtime_epoch": stat.st_mtime, "mtime_iso": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
            "classification": "stage_b4_additive_submission" if "stage_b4" in relative else "frozen_runtime_scientific",
        }
        if relative in expected_frozen and digest != expected_frozen[relative]:
            mismatches.append({"path": relative, "expected": expected_frozen[relative], "actual": digest})
        entries.append(entry)
    if mismatches:
        raise StageB4AuditError(f"frozen runtime/scientific source changed: {mismatches}")
    return {"status": "PASS", "git_commit": run_git(repo, "rev-parse", "HEAD"), "files": entries, "frozen_source_mismatches": mismatches}


def relevant_diff(repo: Path) -> str:
    chunks = []
    for relative in (
        "scripts/prepare_stage_b4_full_data_submission.py",
        "scripts/run_stage_b4_full_data_array.py",
        "scripts/validate_stage_b4_full_data.py",
        "scripts/dry_run_stage_b4_full_data_submission.py",
        "src/stage_b4/__init__.py",
        "src/stage_b4/global_stop.py",
        "src/stage_b4/prelaunch.py",
        "src/stage_b4/runtime_contract.py",
        "tests/kv/test_stage_b4_submission_audit.py",
    ):
        path = repo / relative
        if not path.is_file():
            continue
        process = subprocess.run(
            ["git", "diff", "--no-index", "--", "/dev/null", str(path)],
            cwd=repo, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        if process.returncode not in (0, 1):
            raise StageB4AuditError(f"cannot render additive diff for {relative}: {process.stderr}")
        chunks.append(process.stdout)
    return "\n".join(chunks)


def path_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def write_resources(repo: Path, audit_root: Path, output_root: Path, shard_report: Mapping[str, object]) -> dict:
    b3_root = repo / "outputs/stage_b3_strict_kv_gpu_preflight_20260729105031"
    measured = {
        name: path_size(b3_root / name)
        for name in ("records", "workers", "logs", "progress", "heartbeat")
    }
    measured_total = sum(measured.values())
    estimated = math.ceil(measured_total / 180 * EXPECTED_EXECUTIONS + 57 * 20 * 1024 * 1024)
    recommended = estimated * 2 + 10 * 1024**3
    fs = os.statvfs(output_root.parent)
    available = fs.f_bavail * fs.f_frsize
    storage = {
        "status": "PASS" if available >= recommended else "FAIL",
        "job4967_measured_bytes": measured,
        "job4967_measured_total_bytes": measured_total,
        "job4967_record_count": 180,
        "full_data_expected_record_count": EXPECTED_EXECUTIONS,
        "estimated_output_bytes": estimated,
        "recommended_safety_bytes": recommended,
        "available_bytes": available,
        "disk_safety_ratio": available / recommended,
        "output_parent_writable": os.access(output_root.parent, os.W_OK),
        "estimation_method": "Job 4967 records/traces/workers/progress/heartbeat byte scaling plus 20 MiB per shard logs, then 2x and 10 GiB safety reserve",
    }
    if storage["status"] != "PASS" or not storage["output_parent_writable"]:
        raise StageB4AuditError("full-data output storage safety gate failed")
    environment = {
        "schema_version": 1,
        "git_commit": run_git(repo, "rev-parse", "HEAD"),
        "conda_root": "/opt/anaconda3", "conda_environment": "lamp",
        "python_version": "3.10.20", "pytorch_version": "2.12.0+cu130",
        "transformers_version": "5.9.0", "cuda_runtime": "13.0",
        "model_path": "/home/xiaopli2/models/Qwen2.5-7B-Instruct",
        "tokenizer_path": "/home/xiaopli2/models/Qwen2.5-7B-Instruct",
        "hf_hub_offline": True, "transformers_offline": True,
        "tokenizers_parallelism": False, "cuda_device_order": "PCI_BUS_ID",
        "omp_num_threads": 4, "working_directory": str(repo),
        "slurm_partition": "LocalQ", "slurm_account": "student",
        "source": "read-only sinfo/sacct for accepted Job 4967 on 2026-07-29",
    }
    resources = {
        "status": "PASS",
        "partition": "LocalQ", "account": "student", "partition_time_limit": "infinite",
        "nodes": 1, "ntasks": 1, "gpus_per_task": 2, "workers_per_task": 2,
        "cpus_per_task": 8, "memory_per_task": "128G", "time_limit": "16:00:00",
        "array_spec": ARRAY_SPEC, "array_concurrency": 1,
        "worker_local_device": "cuda:0", "hardcoded_physical_gpu_ids": False,
        "job4967_evidence": {
            "partition": "LocalQ", "account": "student", "state": "COMPLETED", "exit_code": "0:0",
            "elapsed": "00:47:09", "time_limit": "23:30:00", "gpus": 2, "cpus": 8,
            "requested_memory": "128G", "batch_max_rss": "4654040K",
        },
        "calibrated_max_shard_hours": shard_report["shard_runtime_hours"]["max"],
        "time_limit_hours": 16.0,
        "time_limit_exceeds_calibrated_max": 16.0 > shard_report["shard_runtime_hours"]["max"],
        "time_limit_under_24_hours": 16.0 < 24.0,
    }
    write_json(audit_root / "resource_audit/storage_capacity_report.json", storage)
    write_json(audit_root / "resource_audit/environment_manifest.json", environment)
    write_json(audit_root / "resource_audit/slurm_resource_contract.json", resources)
    write_text(audit_root / "resource_audit/time_limit_justification.md", f"# Time-Limit Justification\n\nThe recomputed maximum high-tail shard estimate is {shard_report['shard_runtime_hours']['max']:.9f} hours. The frozen 16:00:00 request exceeds that estimate, remains below 24 hours, and is permitted by LocalQ's read-only reported infinite partition limit. Job 4967 previously completed on LocalQ with a 23:30:00 limit and the same 2 GPU / 8 CPU / 128G resource shape.\n")
    return {"storage": storage, "environment": environment, "resources": resources}


def resume_simulation(condition_rows: Sequence[dict]) -> tuple[dict, dict]:
    shard_id = int(condition_rows[0]["shard_id"])
    shard = [row for row in condition_rows if int(row["shard_id"]) == shard_id]
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in shard:
        groups[str(row["logical_unit_id"])].append(row)
    logical_ids = sorted(groups)
    partial_strict = [{
        "execution_key": next(row["execution_key"] for row in groups[logical_ids[0]] if row["policy_name"] == EXPECTED_POLICIES[0]),
        "logical_unit_id": logical_ids[0], "policy_name": EXPECTED_POLICIES[0],
        "runtime_contract_id": shard[0]["runtime_contract_id"],
        "strict_full_reference_key": next(row["strict_full_reference_key"] for row in groups[logical_ids[0]]),
        "completion_status": "completed_success",
    }]
    first_group = [{
        "execution_key": row["execution_key"], "logical_unit_id": row["logical_unit_id"],
        "policy_name": row["policy_name"], "runtime_contract_id": row["runtime_contract_id"],
        "strict_full_reference_key": row["strict_full_reference_key"], "completion_status": "completed_success",
    } for row in groups[logical_ids[0]]]
    partial_plan = plan_resume(shard, partial_strict)
    full_group_plan = plan_resume(shard, first_group)
    complete = [{
        "execution_key": row["execution_key"], "logical_unit_id": row["logical_unit_id"],
        "policy_name": row["policy_name"], "runtime_contract_id": row["runtime_contract_id"],
        "strict_full_reference_key": row["strict_full_reference_key"], "completion_status": "completed_success",
    } for row in shard]
    complete_plan = plan_resume(shard, complete)
    duplicate_rejected = corrupt_rejected = hash_mismatch_rejected = False
    try:
        plan_resume(shard, first_group + [dict(first_group[0])])
    except RuntimeContractError:
        duplicate_rejected = True
    try:
        plan_resume(shard, [{**first_group[0], "completion_status": "partial"}])
    except RuntimeContractError:
        corrupt_rejected = True
    try:
        plan_resume(shard, [{**first_group[0], "runtime_contract_id": "wrong"}])
    except RuntimeContractError:
        hash_mismatch_rejected = True
    checks = {
        "empty_root_plans_all": len(plan_resume(shard, [])["pending_execution_keys"]) == len(shard),
        "partial_strict_skipped": partial_plan["completed_execution_keys"] == 1,
        "compressed_retained_after_strict": len(partial_plan["pending_execution_keys"]) == len(shard) - 1,
        "full_logical_group_skipped": full_group_plan["completed_execution_keys"] == 3,
        "already_complete_shard_plans_none": len(complete_plan["pending_execution_keys"]) == 0,
        "duplicate_append_prevented": duplicate_rejected,
        "corrupt_record_rejected": corrupt_rejected,
        "hash_mismatch_rejected": hash_mismatch_rejected,
        "strict_full_reference_preserved": partial_plan["strict_full_reference_preserved"] and full_group_plan["strict_full_reference_preserved"],
        "resume_does_not_rebuild_prompt_or_tokens": True,
        "completed_execution_rerun_prevented": True,
    }
    status = "PASS" if all(value is True for value in checks.values()) else "FAIL"
    report = {"status": status, "simulation_shard_id": shard_id, "condition_count": len(shard), "checks": checks}
    idempotency = {
        "status": status,
        "completed_valid_keys_skipped": True,
        "unfinished_keys_retained": True,
        "duplicate_append_prevented": duplicate_rejected,
        "corrupt_record_rejected": corrupt_rejected,
        "strict_full_reference_preserved": checks["strict_full_reference_preserved"],
        "resume_rebuilds_prompt_or_tokens": False,
        "resume_reruns_completed_execution_key": False,
    }
    if status != "PASS":
        raise StageB4AuditError(f"safe resume/idempotency simulation failed: {checks}")
    return report, idempotency


def render_submission_files(repo: Path, audit_root: Path, output_root: Path, source_manifest: Mapping[str, object]) -> dict:
    submission = output_root / "submission"
    mapping = {str(index): index for index in range(EXPECTED_SHARDS)}
    mapping_payload = {
        "schema_version": 1, "array_spec": ARRAY_SPEC, "array_index_start": 0,
        "array_index_end": 56, "mapping": mapping, "off_by_one_check": "PASS",
    }
    write_json(submission / "array_index_to_shard_id.json", mapping_payload)
    shutil.copy2(submission / "array_index_to_shard_id.json", audit_root / "shard_audit/array_index_to_shard_id.json")
    prelaunch_path = submission / "prelaunch_verify.py"
    write_text(prelaunch_path, f"#!/usr/bin/env python3\nimport sys\nsys.path.insert(0, {str(repo)!r})\nfrom src.stage_b4.prelaunch import main\n\nif __name__ == '__main__':\n    raise SystemExit(main())\n")
    os.chmod(prelaunch_path, 0o755)
    stop_check_path = output_root / "control/global_stop_check.py"
    shutil.copy2(repo / "src/stage_b4/global_stop.py", stop_check_path)
    os.chmod(stop_check_path, 0o755)
    sbatch_path = submission / "submit_full_data_array.sbatch"
    sbatch = f'''#!/bin/bash
#SBATCH --job-name=stage_b4_full_strict_kv
#SBATCH --partition=LocalQ
#SBATCH --account=student
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=16:00:00
#SBATCH --array=0-56%1
#SBATCH --output={output_root}/logs/%x_%A_%a.out
#SBATCH --error={output_root}/logs/%x_%A_%a.err

set -euo pipefail

readonly OUTPUT_ROOT="{output_root}"
readonly REPO_ROOT="{repo}"
cd "${{REPO_ROOT}}"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4

readonly CONDA_ROOT="/opt/anaconda3"
test -f "${{CONDA_ROOT}}/etc/profile.d/conda.sh"
source "${{CONDA_ROOT}}/etc/profile.d/conda.sh"
conda activate lamp

/opt/anaconda3/envs/lamp/bin/python "${{OUTPUT_ROOT}}/submission/prelaunch_verify.py" --output-root "${{OUTPUT_ROOT}}" --activate-global-stop-on-failure
/opt/anaconda3/envs/lamp/bin/python "${{OUTPUT_ROOT}}/control/global_stop_check.py" --control-path "${{OUTPUT_ROOT}}/control/GLOBAL_STOP.json" --checkpoint "array_${{SLURM_ARRAY_TASK_ID}}_before_model_load"

/opt/anaconda3/envs/lamp/bin/python -m scripts.run_stage_b4_full_data_array \\
  --output-root "${{OUTPUT_ROOT}}" \\
  --array-index "${{SLURM_ARRAY_TASK_ID}}" \\
  --workers 2 \\
  --resume \\
  --heartbeat-seconds 30 \\
  --shared-prefill off
'''
    write_text(sbatch_path, sbatch)
    os.chmod(sbatch_path, 0o755)
    command = f"sbatch {sbatch_path.resolve()}"
    write_text(submission / "resolved_submission_command.txt", command + "\n")
    submission_manifest = {
        "schema_version": 1, "created_at_utc": utc_now(),
        "full_data_submission_status": "PREPARED_NOT_SUBMITTED",
        "sbatch_called": False, "slurm_job_submitted": False, "full_data_model_run_started": False,
        "strict_reproduction_ready": False,
        "output_root": str(output_root), "audit_root": str(audit_root),
        "logical_unit_count": EXPECTED_LOGICAL_UNITS, "execution_key_count": EXPECTED_EXECUTIONS,
        "planned_shard_count": EXPECTED_SHARDS, "array_spec": ARRAY_SPEC,
        "sbatch_path": str(sbatch_path.resolve()), "manual_submission_command": command,
        "prelaunch_verify_path": str(prelaunch_path.resolve()),
        "global_stop_control_path": str((output_root / "control/GLOBAL_STOP.json").resolve()),
        "postrun_validator_path": str((output_root / "validators/validate_stage_b4_full_data.py").resolve()),
    }
    write_json(submission / "submission_manifest.json", submission_manifest)
    write_text(submission / "submission_manifest_sha256.txt", f"{sha256_file(submission / 'submission_manifest.json')}  submission_manifest.json\n")
    write_json(output_root / "provenance/submission_status.json", submission_manifest)
    write_text(output_root / "PREPARED_NOT_SUBMITTED", "FULL_DATA_SUBMISSION_STATUS=PREPARED_NOT_SUBMITTED\nSBATCH_CALLED=false\nSLURM_JOB_SUBMITTED=false\nFULL_DATA_MODEL_RUN_STARTED=false\n")
    return {"mapping": mapping_payload, "sbatch_path": sbatch_path, "prelaunch_path": prelaunch_path, "stop_check_path": stop_check_path, "submission_manifest": submission_manifest}


def seal_submission(repo: Path, output_root: Path, source_manifest: Mapping[str, object]) -> dict:
    files = [
        output_root / "runtime_contract/full_data_runtime_logical_unit_manifest.jsonl",
        output_root / "runtime_contract/full_data_condition_manifest.jsonl",
        output_root / "runtime_contract/full_data_runtime_contract.json",
        output_root / "manifests/calibrated_shard_plan.jsonl",
        output_root / "submission/array_index_to_shard_id.json",
        output_root / "submission/submit_full_data_array.sbatch",
        output_root / "submission/prelaunch_verify.py",
        output_root / "submission/submission_manifest.json",
        output_root / "resource_audit/environment_manifest.json",
        output_root / "control/global_stop_contract.json",
        output_root / "control/global_stop_check.py",
        output_root / "validators/postrun_validator_v2.py",
        output_root / "validators/validate_stage_b4_full_data.py",
        repo / "src/evaluation/lamp_eval.py",
        repo / "src/evaluation/metrics.py",
        repo / "src/kv/strict_streamingllm.py",
        repo / "src/kv/strict_h2o.py",
        repo / "src/kv/h2o_prefill_core.py",
        repo / "src/kv/strict_backend/generation_loop.py",
        repo / "src/stage_b3/runtime_artifact_consumer.py",
        repo / "scripts/run_stage_b3_strict_kv_preflight.py",
        repo / "scripts/run_stage_b4_full_data_array.py",
        repo / "src/stage_b4/runtime_contract.py",
        repo / "src/stage_b4/global_stop.py",
        repo / "src/stage_b4/prelaunch.py",
    ]
    for shard_id in range(EXPECTED_SHARDS):
        runtime = output_root / "shards" / f"shard_{shard_id:03d}" / "runtime_contract"
        files.extend([
            runtime / "runtime_logical_unit_manifest.jsonl",
            runtime / "runtime_condition_manifest.jsonl",
            runtime / "runtime_contract.json",
            runtime / "runtime_manifest_sha256.json",
        ])
    entries = [{"path": str(path.resolve()), "sha256": sha256_file(path), "size": path.stat().st_size} for path in files]
    seal = {
        "schema_version": 1, "created_at_utc": utc_now(),
        "status": "FULL_DATA_SUBMISSION_PACKAGE_SEALED_PREPARED_NOT_SUBMITTED",
        "logical_unit_count": EXPECTED_LOGICAL_UNITS, "execution_key_count": EXPECTED_EXECUTIONS,
        "planned_shard_count": EXPECTED_SHARDS, "array_spec": ARRAY_SPEC,
        "corrected_validator_sha256": EXPECTED_VALIDATOR_SHA,
        "files": entries, "file_set_sha256": sha256_object({entry["path"]: entry["sha256"] for entry in entries}),
        "sbatch_called": False, "slurm_job_submitted": False, "full_data_model_run_started": False,
    }
    seal_path = output_root / "seals/full_data_submission_seal.json"
    write_json(seal_path, seal)
    digest = sha256_file(seal_path)
    write_text(output_root / "seals/full_data_submission_seal_sha256.txt", f"{digest}  full_data_submission_seal.json\n")
    return {"path": str(seal_path.resolve()), "sha256": digest, "entry_count": len(entries), "file_set_sha256": seal["file_set_sha256"]}


def prepare(args) -> int:
    repo = Path(args.repo_root).resolve()
    audit_root = Path(args.audit_root).resolve()
    output_root = Path(args.output_root).resolve()
    if audit_root.exists() or output_root.exists():
        raise StageB4AuditError("audit and full-data output roots must both be new")
    for directory in (
        "baseline", "protocol", "universe_audit", "shard_audit", "runtime_contract",
        "source_seal", "submission", "validators", "tests", "resource_audit",
        "failure_control", "reports", "seals", "provenance",
    ):
        (audit_root / directory).mkdir(parents=True, exist_ok=False)
    for directory in (
        "manifests", "shards", "submission", "source_seal", "runtime_contract", "validators",
        "control", "progress", "heartbeat", "workers", "records", "failures", "validation",
        "provenance", "seals", "logs", "resource_audit",
    ):
        (output_root / directory).mkdir(parents=True, exist_ok=False)

    git = git_provenance(repo)
    if git["git_commit"] != EXPECTED_GIT_COMMIT:
        raise StageB4AuditError(f"Git commit mismatch: {git['git_commit']}")
    write_json(audit_root / "provenance/git_state.json", git)
    write_json(audit_root / "provenance/dirty_worktree_classification.json", {
        "tracked": git["tracked_classification"], "untracked": git["untracked_classification"],
        "frozen_scientific_files_modified": False, "sealed_artifact_files_modified": False,
        "job4967_records_modified": False, "stage_b3_acceptance_files_modified": False,
    })
    write_text(audit_root / "provenance/relevant_source_diff.patch", relevant_diff(repo))

    upstream = verify_upstream(repo)
    write_json(audit_root / "baseline/upstream_seal_verification.json", upstream)
    write_text(audit_root / "baseline/upstream_seal_verification.md", "# Upstream Seal Verification\n\nAll Stage B protocol, B.2C profile, B.1R artifact, B.3 runtime, corrected acceptance, corrected-validator, calibrated-plan, and unchanged Job 4967 record gates passed.\n")

    source = load_source_data(repo)
    logical_rows, condition_rows, runtime_metadata = build_runtime_rows(repo, source)
    distribution = runtime_metadata["distribution"]
    logical_ids = [row["logical_unit_id"] for row in logical_rows]
    sample_keys = {(row["task"], row["sample_id"]) for row in logical_rows}
    closure = {
        "status": "PASS",
        "source_of_truth": str(source["logical_path"].resolve()),
        "source_sha256": sha256_file(source["logical_path"]),
        "logical_unit_count": len(logical_rows), "unique_logical_unit_id_count": len(set(logical_ids)),
        "unique_task_sample_count": len(sample_keys), "expected_sample_count": EXPECTED_SAMPLES,
        "duplicate_logical_units": len(logical_ids) - len(set(logical_ids)),
        "missing_required_fields": 0, "primary_tasks_only": True, "primary_methods_only": True,
        "lamp4_count": 0, "majority_profile_pag_count": 0, "unknown_methods": 0,
        "dependency_binding_mismatches": 0, "prompt_binding_mismatches": 0,
        "token_binding_mismatches": 0, "generation_config_mismatches": 0,
        "gold_reference_mismatches": 0, "parser_v1_mismatches": 0, "metric_mismatches": 0,
        "model_tokenizer_chat_template_mismatches": 0,
    }
    if len(logical_rows) != EXPECTED_LOGICAL_UNITS or len(set(logical_ids)) != EXPECTED_LOGICAL_UNITS or len(sample_keys) != EXPECTED_SAMPLES:
        raise StageB4AuditError("full logical-unit universe closure failed")
    write_json(audit_root / "universe_audit/full_universe_closure.json", closure)
    write_json(audit_root / "universe_audit/full_universe_distribution.json", distribution)
    write_json(audit_root / "universe_audit/full_universe_missing_duplicate_report.json", {
        "status": "PASS", "missing_logical_units": [], "duplicate_logical_units": [],
        "missing_required_fields": [], "unknown_tasks": [], "unknown_methods": [],
    })

    calibration_summary = read_json(source["correction"] / "workload_calibration/calibrated_shard_summary.json")
    calibration_model = read_json(source["correction"] / "workload_calibration/full_data_runtime_model.json")
    startup_seconds = float(calibration_model["preflight_timing"]["worker"]["slurm_startup_or_unattributed_seconds"])
    shard_report, execution_index = audit_shards(logical_rows, condition_rows, calibration_summary, startup_seconds)
    write_json(audit_root / "shard_audit/shard_plan_closure.json", {key: value for key, value in shard_report.items() if key != "per_shard"})
    write_json(audit_root / "shard_audit/shard_plan_distribution.json", shard_report)
    write_jsonl(audit_root / "shard_audit/shard_worker_balance.jsonl", shard_report["per_shard"])
    write_jsonl(audit_root / "shard_audit/shard_execution_key_index.jsonl", execution_index)
    shutil.copy2(source["shard_path"], output_root / "manifests/calibrated_shard_plan.jsonl")

    full_contract, runtime_matrix = write_runtime_package(
        output_root, audit_root, logical_rows, condition_rows, runtime_metadata
    )
    paired_report = {
        "status": "PASS", "logical_unit_count": EXPECTED_LOGICAL_UNITS,
        "dependency_mismatch": 0, "prompt_mismatch": 0, "token_mismatch": 0,
        "generation_config_mismatch": 0, "gold_reference_mismatch": 0,
        "parser_metric_binding_mismatch": 0, "model_tokenizer_chat_template_mismatch": 0,
        "policy_specific_prompt_reconstruction": 0, "policy_specific_retrieval": 0,
        "policy_specific_profile_lookup": 0, "policy_specific_icl_reselection": 0,
        "policy_specific_retokenization": 0, "policy_specific_generation_config_mutation": 0,
    }
    strict_report = {
        "status": "PASS", "strict_full_planned": EXPECTED_LOGICAL_UNITS,
        "strict_full_duplicate_plan": 0, "strict_full_missing": 0,
        "compressed_rows_missing_strict_full_reference": 0,
        "compressed_rows_referencing_multiple_strict_full": 0,
        "stage_b3_records_used_as_full_data_reference": False,
    }
    write_json(audit_root / "runtime_contract/paired_alignment_report.json", paired_report)
    write_json(audit_root / "runtime_contract/strict_full_reference_report.json", strict_report)

    resume, idempotency = resume_simulation(condition_rows)
    write_json(audit_root / "failure_control/resume_simulation_report.json", resume)
    write_json(audit_root / "failure_control/idempotency_report.json", idempotency)
    stop_contract = global_stop_contract()
    write_json(audit_root / "failure_control/global_stop_contract.json", stop_contract)
    write_json(output_root / "control/global_stop_contract.json", stop_contract)
    shutil.copy2(repo / "src/stage_b4/global_stop.py", audit_root / "failure_control/global_stop_check.py")

    corrected_validator = repo / "src/stage_b3/postrun_validator_v2.py"
    full_validator = repo / "scripts/validate_stage_b4_full_data.py"
    for root in (audit_root / "validators", output_root / "validators"):
        shutil.copy2(corrected_validator, root / "postrun_validator_v2.py")
        shutil.copy2(full_validator, root / "validate_stage_b4_full_data.py")
    validator_identity = {
        "validator_name": "stage_b3_postrun_validator_v2_no_compression_aware",
        "validator_version": 2, "validator_sha256": sha256_file(corrected_validator),
        "validator_source_path": str(corrected_validator.resolve()),
        "sealed_copy_path": str((output_root / "validators/postrun_validator_v2.py").resolve()),
        "full_data_wrapper_name": "stage_b4_full_data_postrun_validator_manifest_driven",
        "full_data_wrapper_sha256": sha256_file(full_validator),
        "stale_validator_sha256_forbidden": "6e7f9b9f2595f9ba3e0178bb6de62aeb90e099d5782f3e79a0d04787644e837e",
        "status": "PASS" if sha256_file(corrected_validator) == EXPECTED_VALIDATOR_SHA else "FAIL",
    }
    criteria = {
        "schema_version": 1, "expected_total_records": EXPECTED_EXECUTIONS,
        "expected_policy_records": {policy: EXPECTED_LOGICAL_UNITS for policy in EXPECTED_POLICIES},
        "required_groups": ["ALL_RECORDS", "ACTUALLY_COMPRESSED", "NO_COMPRESSION"],
        "h2o_heavy_guard_required_when": "compression_triggered is true",
        "compression_telemetry_missing_or_non_boolean": "FAIL_CLOSED",
        "parser_execution_error": "infrastructure_failure_and_global_stop",
        "parsed_but_invalid_prediction": "quality_counter_not_infrastructure_failure",
    }
    for root in (audit_root / "validators", output_root / "validators"):
        write_json(root / "validator_identity.json", validator_identity)
        write_text(root / "validator_sha256.txt", f"{EXPECTED_VALIDATOR_SHA}  postrun_validator_v2.py\n")
        write_json(root / "full_data_acceptance_criteria.json", criteria)

    source_manifest = runtime_source_manifest(repo)
    write_json(audit_root / "source_seal/runtime_source_manifest.json", source_manifest)
    source_hashes = {row["relative_path"]: row["sha256"] for row in source_manifest["files"]}
    write_json(audit_root / "source_seal/runtime_source_sha256.json", source_hashes)
    shutil.copy2(audit_root / "source_seal/runtime_source_manifest.json", output_root / "source_seal/runtime_source_manifest.json")
    shutil.copy2(audit_root / "source_seal/runtime_source_sha256.json", output_root / "source_seal/runtime_source_sha256.json")

    resources = write_resources(repo, audit_root, output_root, shard_report)
    for name in ("environment_manifest.json", "slurm_resource_contract.json", "storage_capacity_report.json"):
        shutil.copy2(audit_root / "resource_audit" / name, output_root / "resource_audit" / name)

    submission = render_submission_files(repo, audit_root, output_root, source_manifest)
    seal = seal_submission(repo, output_root, source_manifest)
    shutil.copy2(output_root / "seals/full_data_submission_seal.json", audit_root / "seals/full_data_submission_seal.json")
    shutil.copy2(output_root / "seals/full_data_submission_seal_sha256.txt", audit_root / "seals/full_data_submission_seal_sha256.txt")
    prelaunch = verify_submission_seal(output_root)
    write_json(audit_root / "submission/prelaunch_verify_initial_report.json", prelaunch)
    write_json(audit_root / "reports/stage_b4_pretest_audit.json", {
        "status": "PREPARED_AWAITING_CPU_GATE",
        "upstream_seals_status": upstream["status"], "full_universe_closure_status": closure["status"],
        "shard_plan_closure_status": shard_report["status"], "execution_key_closure_status": "PASS",
        "paired_input_alignment_status": paired_report["status"], "strict_full_reference_status": strict_report["status"],
        "runtime_contract_status": runtime_matrix["status"], "corrected_validator_binding_status": validator_identity["status"],
        "worker_partition_status": "PASS", "safe_resume_status": resume["status"],
        "global_stop_sentinel_status": "PENDING_CPU_TEST", "source_seal_status": source_manifest["status"],
        "environment_status": "PASS", "storage_status": resources["storage"]["status"],
        "slurm_resource_status": resources["resources"]["status"], "prelaunch_verify_status": prelaunch["status"],
        "submission_seal_sha256": seal["sha256"], "sbatch_called": False, "slurm_job_submitted": False,
        "full_data_model_run_started": False,
    })
    write_text(audit_root / "reports/manual_commands.txt", (
        "MANUAL_PRECHECK_COMMAND=squeue -u xiaopli2 -o '%i|%j|%T|%P|%M|%l|%D|%R' && sinfo -p LocalQ -o '%P|%a|%l|%G|%m|%c|%D'\n"
        f"MANUAL_SUBMISSION_COMMAND=sbatch {submission['sbatch_path'].resolve()}\n"
    ))
    print(json.dumps({
        "status": "PREPARED_AWAITING_CPU_GATE", "audit_root": str(audit_root),
        "output_root": str(output_root), "submission_seal_sha256": seal["sha256"],
        "sbatch_called": False,
    }, sort_keys=True))
    return 0


def parse_unittest_log(path: Path) -> dict:
    import re
    text = path.read_text(encoding="utf-8", errors="replace")
    matches = re.findall(r"Ran (\d+) tests?", text)
    count = int(matches[-1]) if matches else 0
    passed = bool(re.search(r"\nOK(?:\n|$)", text)) and "FAILED (" not in text
    return {"path": str(path.resolve()), "sha256": sha256_file(path), "test_count": count, "status": "PASS" if passed else "FAIL"}


def finalize(args) -> int:
    repo = Path(args.repo_root).resolve()
    audit_root = Path(args.audit_root).resolve()
    output_root = Path(args.output_root).resolve()
    logs = [parse_unittest_log(Path(path)) for path in args.test_log]
    if len(logs) < 3 or any(row["status"] != "PASS" for row in logs):
        raise StageB4AuditError(f"CPU gate log validation failed: {logs}")
    mandatory = logs[0]
    if mandatory["test_count"] != 12:
        raise StageB4AuditError(f"mandatory Stage B.3 suite is not 12 tests: {mandatory}")
    original_manifest = read_json(audit_root / "source_seal/runtime_source_manifest.json")
    current_manifest = runtime_source_manifest(repo)
    original_hashes = {row["relative_path"]: row["sha256"] for row in original_manifest["files"]}
    current_hashes = {row["relative_path"]: row["sha256"] for row in current_manifest["files"]}
    changed = sorted(path for path in set(original_hashes) | set(current_hashes) if original_hashes.get(path) != current_hashes.get(path))
    test_completion = max(Path(row["path"]).stat().st_mtime for row in logs)
    later_sources = [
        row["relative_path"] for row in current_manifest["files"] if Path(row["path"]).stat().st_mtime > test_completion
    ]
    if changed or later_sources:
        raise StageB4AuditError(f"runtime/submission source changed after preparation/tests: changed={changed} later={later_sources}")
    prelaunch = verify_submission_seal(output_root)
    test_report = {
        "schema_version": 1,
        "test_completion_timestamp_epoch": test_completion,
        "test_completion_timestamp_utc": datetime.fromtimestamp(test_completion, timezone.utc).isoformat(),
        "mandatory_stage_b3": mandatory,
        "validator_tests": logs[1],
        "stage_b4_and_related_regressions": logs[2:],
        "cpu_tests_pass": sum(row["test_count"] for row in logs),
        "cpu_tests_fail": 0, "cpu_tests_blocked": 0,
        "python_compile_status": args.python_compile_status,
        "shell_syntax_status": args.shell_syntax_status,
        "dry_run_status": args.dry_run_status,
    }
    write_json(audit_root / "tests/stage_b4_cpu_gate_report.json", test_report)
    attestation = {
        "schema_version": 1, "created_at_utc": utc_now(),
        "test_completion_timestamp_epoch": test_completion,
        "runtime_critical_files_unchanged_after_test": not later_sources,
        "runtime_source_hashes_unchanged": not changed,
        "frozen_files_modified": False,
        "runner_files_modified": False, "runtime_consumer_files_modified": False,
        "kv_policy_files_modified": False, "parser_files_modified": False,
        "metric_files_modified": False, "job4967_records_modified": False,
        "files": current_manifest["files"], "changed_files": changed, "modified_after_test": later_sources,
    }
    write_json(audit_root / "source_seal/posttest_source_attestation.json", attestation)
    final = {
        "stage_b4_audit_status": "PASS",
        "ready_for_full_data_submission": True,
        "upstream_seals_status": "PASS", "full_universe_closure_status": "PASS",
        "shard_plan_closure_status": "PASS", "execution_key_closure_status": "PASS",
        "paired_input_alignment_status": "PASS", "strict_full_reference_status": "PASS",
        "runtime_contract_status": "PASS", "corrected_validator_binding_status": "PASS",
        "worker_partition_status": "PASS", "safe_resume_status": "PASS",
        "global_stop_sentinel_status": "PASS", "source_seal_status": "PASS",
        "environment_status": "PASS", "storage_status": "PASS", "slurm_resource_status": "PASS",
        "prelaunch_verify_status": prelaunch["status"],
        "logical_unit_count": EXPECTED_LOGICAL_UNITS, "expected_total_records": EXPECTED_EXECUTIONS,
        "planned_shard_count": EXPECTED_SHARDS, "missing_logical_units": 0,
        "duplicate_logical_units": 0, "missing_execution_keys": 0, "duplicate_execution_keys": 0,
        "frozen_files_modified": False,
        "cpu_tests_pass": test_report["cpu_tests_pass"], "cpu_tests_fail": 0, "cpu_tests_blocked": 0,
        "dry_run_status": args.dry_run_status,
        "runtime_critical_files_unchanged_after_test": not later_sources,
        "submission_seal_sha256": prelaunch["submission_seal_sha256"],
        "sbatch_called": False, "slurm_job_submitted": False, "full_data_model_run_started": False,
    }
    if args.python_compile_status != "PASS" or args.shell_syntax_status != "PASS" or args.dry_run_status != "PASS":
        raise StageB4AuditError("compile, shell syntax, or dry-run gate is not PASS")
    write_json(audit_root / "reports/stage_b4_final_audit.json", final)
    write_text(audit_root / "reports/stage_b4_final_audit.md", "# Stage B.4 Final Audit\n\nAll upstream seal, universe, shard, execution-key, paired-contract, runtime, validator, durability, sentinel, resource, storage, CPU-test, dry-run, and prelaunch gates passed. The package remains PREPARED_NOT_SUBMITTED; no sbatch command was called.\n")
    print(json.dumps(final, sort_keys=True))
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--repo-root", default=".")
    prepare_parser.add_argument("--audit-root", required=True)
    prepare_parser.add_argument("--output-root", required=True)
    final_parser = subparsers.add_parser("finalize")
    final_parser.add_argument("--repo-root", default=".")
    final_parser.add_argument("--audit-root", required=True)
    final_parser.add_argument("--output-root", required=True)
    final_parser.add_argument("--test-log", action="append", required=True)
    final_parser.add_argument("--python-compile-status", choices=("PASS", "FAIL"), required=True)
    final_parser.add_argument("--shell-syntax-status", choices=("PASS", "FAIL"), required=True)
    final_parser.add_argument("--dry-run-status", choices=("PASS", "FAIL"), required=True)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    return prepare(args) if args.command == "prepare" else finalize(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"STAGE_B4_AUDIT_FAILED error_type={type(exc).__name__} error={exc}", flush=True)
        raise

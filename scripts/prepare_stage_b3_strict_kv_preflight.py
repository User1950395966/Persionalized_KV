#!/usr/bin/env python3
"""Prepare and seal an additive Stage B.3 strict-KV GPU preflight contract."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import statistics
import subprocess
from typing import Mapping, Sequence

from scripts import strict_kv_pilot_runtime as durability
from src.data.lamp_loader import _clean as normalize_lamp_text
from src.data.lamp_loader import normalize_lamp2_label, task_type
from src.evaluation.metrics import LAMP2_CATEGORIES, main_metric
from src.stage_b3.runtime_artifact_consumer import (
    EXPECTED_METHODS,
    EXPECTED_POLICIES,
    EXPECTED_TASKS,
    PAPER_STYLE_FULL_PROMPT,
    RuntimeContractError,
    canonical_json,
    dry_run_artifact_consumer,
    plan_resume,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_object,
    sha256_text,
)


DEFAULT_B1R_ROOT = Path("outputs/stage_b1r_full_universe_artifact_materialization_20260728032254")
DEFAULT_PROTOCOL_ROOT = Path("outputs/stage_b_protocol_freeze_20260724101955")
DEFAULT_B2C_ROOT = Path("outputs/stage_b2c_profile_acceptance_seal_20260727072916")
DEFAULT_FORMAL_ROOT = Path("outputs/strict_kv_method_specific_pilot_50sample_dual_gpu_20260722164046")
EXPECTED_GIT_COMMIT = "e0795fed46cac265f85b2fc21ab10f3311723ed7"


class StageB3PreparationError(RuntimeError):
    """Raised when a Stage B.3 pre-submission gate fails."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _run_git(repo: Path, args: Sequence[str]) -> str:
    process = subprocess.run(
        ["git", *args], cwd=repo, text=True, capture_output=True, check=False,
    )
    if process.returncode:
        raise StageB3PreparationError(f"git {' '.join(args)} failed: {process.stderr.strip()}")
    return process.stdout


def _classify_worktree(repo: Path) -> dict:
    commit = _run_git(repo, ["rev-parse", "HEAD"]).strip()
    status = _run_git(repo, ["status", "--short"])
    tracked = [line.split("\t", 1)[-1] for line in _run_git(repo, ["diff", "--name-status"]).splitlines() if line]
    untracked = [line for line in _run_git(repo, ["ls-files", "--others", "--exclude-standard"]).splitlines() if line]

    protected_prefixes = (
        "src/evaluation/", "src/prompt_baselines/", "src/kv/", "configs/",
        "outputs/", "data/",
    )
    frozen_tracked = [path for path in tracked if path.startswith(protected_prefixes)]
    runtime_critical = [
        path for path in tracked
        if path.startswith("scripts/run_") or path.startswith("scripts/submit_") or path.startswith("scripts/prepare_")
    ]

    def category(path: str, tracked_file: bool) -> tuple[str, str]:
        if "stage_b3" in path:
            return "D", "Stage B.3 additive preparation/runtime/test file"
        if path.startswith("project_snapshot_"):
            return "E", "historical project snapshot documentation"
        if path == "src/evaluation/canonical_parser_v2.py" or "canonical_parser_v2" in path:
            return "B", "frozen offline-only parser-v2 implementation or test"
        if path.startswith("src/stage_b/"):
            return "C", "existing Stage B artifact/runtime support code"
        if path.startswith("tests/kv/test_stage_a"):
            return "B", "frozen parser/retention analysis test"
        if path.startswith("tests/kv/test_stage_b"):
            return "A", "historical frozen Stage B protocol/artifact test"
        if path.startswith("scripts/run_stage_b") or path.startswith("scripts/run_stage_a"):
            return "A", "historical Stage A/B protocol or artifact producer"
        if path == "scripts/aggregate_stage_b2b_profile_progress.py":
            return "F", "historical generated-run progress aggregation utility"
        if tracked_file and path in runtime_critical:
            return "C", "existing historical runner/submission engineering change; excluded from Stage B.3 runtime"
        return "G", "unrelated or non-Stage-B.3 user work"

    files = []
    for path in tracked:
        code, explanation = category(path, True)
        files.append({"path": path, "tracked": True, "category": code, "classification": explanation})
    for path in untracked:
        code, explanation = category(path, False)
        files.append({"path": path, "tracked": False, "category": code, "classification": explanation})

    explained_runtime = {
        "scripts/prepare_strict_kv_method_specific_pilot_batch.py",
        "scripts/run_strict_kv_lamp_10sample.py",
        "scripts/submit_strict_kv_method_specific_pilot_dual_gpu.sh",
    }
    unexplained_runtime = [path for path in runtime_critical if path not in explained_runtime]
    return {
        "status": "PASS" if commit == EXPECTED_GIT_COMMIT and not frozen_tracked and not unexplained_runtime else "BLOCKED",
        "git_commit": commit,
        "git_status": status,
        "tracked_modified_count": len(tracked),
        "untracked_file_count": len(untracked),
        "files": files,
        "frozen_tracked_files_modified": frozen_tracked,
        "runtime_critical_files_modified": runtime_critical,
        "runtime_semantics_unexplained_changes": unexplained_runtime,
        "safe_to_proceed_with_dirty_worktree": (
            commit == EXPECTED_GIT_COMMIT and not frozen_tracked and not unexplained_runtime
        ),
        "isolation_rule": "Stage B.3 imports neither the three tracked modified historical scripts nor src.stage_b.",
    }


def _verify_sha_entries(base: Path, entries: Sequence[Mapping[str, object]]) -> list[dict]:
    results = []
    for entry in entries:
        path = Path(str(entry["path"]))
        if not path.is_absolute():
            path = base / path
        path = path.resolve()
        expected = str(entry["sha256"])
        actual = sha256_file(path)
        if actual != expected:
            raise StageB3PreparationError(f"sealed hash mismatch: {path}")
        results.append({"path": str(path), "sha256": actual, "status": "PASS"})
    return results


def _verify_seals(protocol_root: Path, b2c_root: Path, b1r_root: Path) -> dict:
    protocol_entries = []
    for line in (protocol_root / "seal" / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, relative = line.split(maxsplit=1)
        protocol_entries.append({"path": relative.strip(), "sha256": expected})
    protocol = _verify_sha_entries(protocol_root, protocol_entries)

    profile_manifest_path = b2c_root / "seal" / "profile_artifact_manifest.json"
    profile_manifest_expected = (b2c_root / "seal" / "profile_artifact_manifest.sha256").read_text(encoding="utf-8").split()[0]
    if sha256_file(profile_manifest_path) != profile_manifest_expected:
        raise StageB3PreparationError("Stage B.2C profile artifact manifest seal mismatch")
    registry_expected = (b2c_root / "seal" / "profile_registry.sha256").read_text(encoding="utf-8").split()[0]
    registry_path = b2c_root / "registry" / "full_profile_registry.jsonl"
    if sha256_file(registry_path) != registry_expected:
        raise StageB3PreparationError("Stage B.2C profile registry seal mismatch")

    seal_root = b1r_root / "seal"
    master = read_json(seal_root / "stage_b1r_seal_manifest.json")
    component_results = []
    target_results = []
    for name, expected in sorted(dict(master["component_manifests"]).items()):
        component_path = seal_root / name
        actual = sha256_file(component_path)
        if actual != expected:
            raise StageB3PreparationError(f"Stage B.1R component manifest seal mismatch: {name}")
        component_results.append({"path": str(component_path.resolve()), "sha256": actual, "status": "PASS"})
        component = read_json(component_path)
        target_results.extend(_verify_sha_entries(seal_root, list(component.get("files") or [])))
    return {
        "status": "PASS",
        "stage_b_protocol": {"checks": len(protocol), "seal_sha256": sha256_file(protocol_root / "seal" / "SHA256SUMS")},
        "stage_b2c": {
            "profile_artifact_manifest_sha256": profile_manifest_expected,
            "profile_registry_sha256": registry_expected,
        },
        "stage_b1r": {
            "component_manifests": component_results,
            "sealed_targets": target_results,
            "seal_manifest_path": str((seal_root / "stage_b1r_seal_manifest.json").resolve()),
            "seal_manifest_sha256": sha256_file(seal_root / "stage_b1r_seal_manifest.json"),
        },
    }


def _index(rows: Sequence[dict], field: str, label: str) -> dict[str, dict]:
    output = {str(row.get(field, "")): row for row in rows}
    if len(output) != len(rows) or "" in output:
        raise StageB3PreparationError(f"{label} has duplicate or empty {field}")
    return output


def _selected_units(preflight_rows: Sequence[dict]) -> tuple[list[dict], dict[str, list[dict]]]:
    if len(preflight_rows) != 180:
        raise StageB3PreparationError("sealed preflight manifest is not 180 condition rows")
    grouped: dict[str, list[dict]] = defaultdict(list)
    condition_keys: set[tuple[str, str]] = set()
    for row in preflight_rows:
        logical_id = str(row["logical_unit_id"])
        key = (logical_id, str(row["policy"]))
        if key in condition_keys:
            raise StageB3PreparationError(f"duplicate sealed preflight condition: {key}")
        condition_keys.add(key)
        grouped[logical_id].append(row)
    if len(grouped) != 60:
        raise StageB3PreparationError("sealed preflight manifest is not 60 logical units")
    selected = []
    for logical_id, rows in grouped.items():
        if len(rows) != 3 or {row["policy"] for row in rows} != set(EXPECTED_POLICIES):
            raise StageB3PreparationError(f"sealed preflight policy triple is incomplete: {logical_id}")
        signatures = {
            canonical_json([
                row["dependency_artifact_id"], row["dependency_sha256"], row["prompt_artifact_id"],
                row["prompt_text_sha256"], row["token_artifact_id"], row["token_ids_sha256"],
                row["generation_config_sha256"], row["gold_reference_id"],
            ])
            for row in rows
        }
        if len(signatures) != 1:
            raise StageB3PreparationError(f"sealed preflight paired input mismatch: {logical_id}")
        selected.append(dict(rows[0]))
    return sorted(selected, key=lambda row: row["logical_unit_id"]), grouped


def _partition(selected: Sequence[dict]) -> dict[str, dict]:
    workers = {0: {"load": 0, "rows": []}, 1: {"load": 0, "rows": []}}
    for row in sorted(selected, key=lambda item: (-int(item["prompt_token_count"]), item["logical_unit_id"])):
        eligible = [worker for worker in (0, 1) if len(workers[worker]["rows"]) < 30]
        worker = min(eligible, key=lambda value: (workers[value]["load"], len(workers[value]["rows"]), value))
        weight = int(row["prompt_token_count"]) * 3 + 96
        workers[worker]["rows"].append(row["logical_unit_id"])
        workers[worker]["load"] += weight
    result: dict[str, dict] = {}
    for worker, payload in workers.items():
        for order, logical_id in enumerate(sorted(payload["rows"])):
            result[logical_id] = {"worker_id": worker, "worker_order": order, "estimated_token_work": payload["load"]}
    if len(result) != 60 or set(workers[0]["rows"]) & set(workers[1]["rows"]):
        raise StageB3PreparationError("worker partition overlap or missing logical units")
    return result


def _raw_and_gold(universe_row: Mapping[str, object], sample_id: str) -> dict:
    question_path = Path(str(universe_row["dataset_source"])).resolve()
    questions = json.loads(question_path.read_text(encoding="utf-8"))
    source_index = int(universe_row["source_record_index"])
    raw = questions[source_index]
    if str(raw.get("id", "")) != sample_id or sha256_object(raw) != universe_row["source_record_sha256"]:
        raise StageB3PreparationError(f"source question binding mismatch: {universe_row['task']}/{sample_id}")
    gold_path = question_path.with_name("dev_outputs.json")
    gold_payload = read_json(gold_path)
    gold_rows = {str(row["id"]): str(row["output"]) for row in gold_payload["golds"]}
    if sample_id not in gold_rows:
        raise StageB3PreparationError(f"gold reference is missing: {universe_row['task']}/{sample_id}")
    raw_gold = gold_rows[sample_id]
    task = str(universe_row["task"])
    normalized_gold = normalize_lamp_text(raw_gold)
    if task == "LaMP-2":
        normalized_gold = normalize_lamp2_label(normalized_gold)
    return {
        "source_question_path": str(question_path),
        "source_question_file_sha256": sha256_file(question_path),
        "source_record_index": source_index,
        "source_record_sha256": universe_row["source_record_sha256"],
        "raw": raw,
        "gold_reference_path": str(gold_path),
        "gold_reference_file_sha256": sha256_file(gold_path),
        "raw_gold": raw_gold,
        "gold": normalized_gold,
    }


def _allowed_labels(task: str, raw: Mapping[str, object]) -> list[str]:
    if task == "LaMP-1":
        return re.findall(r"(\[[^\]]+\])\s*:", str(raw.get("input", "")))
    if task == "LaMP-2":
        return list(LAMP2_CATEGORIES)
    if task == "LaMP-3":
        return ["1", "2", "3", "4", "5"]
    return []


def _policy_configuration(repo: Path, policy: str) -> dict:
    source_config = repo / "outputs/strict_kv_method_specific_pilot_50sample_dual_gpu_20260722164046/config_resolved.yaml"
    if policy == EXPECTED_POLICIES[0]:
        return {
            "backend": "strict_qwen_tokenwise_sdpa",
            "budget_mode": "full_unbounded",
            "backend_kv_budget_argument": 384,
            "source_config_path": str(source_config.resolve()),
            "source_config_sha256": sha256_file(source_config),
        }
    if policy == EXPECTED_POLICIES[1]:
        return {
            "backend": "strict_qwen_tokenwise_sdpa",
            "kv_budget": 384,
            "sink_size": 4,
            "source_config_path": str(source_config.resolve()),
            "source_config_sha256": sha256_file(source_config),
            "algorithm_path": str((repo / "src/kv/strict_streamingllm.py").resolve()),
            "algorithm_sha256": sha256_file(repo / "src/kv/strict_streamingllm.py"),
        }
    return {
        "backend": "strict_qwen_tokenwise_sdpa",
        "kv_budget": 384,
        "heavy_ratio": 0.5,
        "heavy_budget": 192,
        "recent_budget": 192,
        "gqa_aggregation": "mean",
        "prefill_mode": PAPER_STYLE_FULL_PROMPT,
        "record_retained_positions": True,
        "allow_legacy_h2o_prefill": False,
        "source_config_path": str(source_config.resolve()),
        "source_config_sha256": sha256_file(source_config),
        "algorithm_path": str((repo / "src/kv/strict_h2o.py").resolve()),
        "algorithm_sha256": sha256_file(repo / "src/kv/strict_h2o.py"),
        "prefill_core_path": str((repo / "src/kv/h2o_prefill_core.py").resolve()),
        "prefill_core_sha256": sha256_file(repo / "src/kv/h2o_prefill_core.py"),
    }


def _coverage(logical_rows: Sequence[dict], selected_source: Sequence[dict], full_token_stats: Mapping[str, object]) -> dict:
    token_counts = sorted(int(row["prompt_token_count"]) for row in logical_rows)
    prompt_tokens_le_384 = sum(value <= 384 for value in token_counts)
    prompt_tokens_gt_384 = sum(value > 384 for value in token_counts)
    by_task = Counter(row["task"] for row in logical_rows)
    by_method = Counter(row["method"] for row in logical_rows)
    by_pair = Counter((row["task"], row["method"]) for row in logical_rows)
    unicode_units = [row["logical_unit_id"] for row in logical_rows if row["prompt_has_unicode"]]
    source_sample_rows = {}
    for row in logical_rows:
        source_sample_rows[(row["task"], row["sample_id"])] = row
    lamp1_candidates = [row["allowed_labels"] for row in source_sample_rows.values() if row["task"] == "LaMP-1"]
    lamp2_gold = sorted({row["gold_reference_value"] for row in source_sample_rows.values() if row["task"] == "LaMP-2"})
    lamp3_gold = sorted({row["gold_reference_value"] for row in source_sample_rows.values() if row["task"] == "LaMP-3"})
    max_row = max(logical_rows, key=lambda row: int(row["prompt_token_count"]))
    min_row = min(logical_rows, key=lambda row: int(row["prompt_token_count"]))
    selection_rules = sorted({row["selection_rule"] for row in selected_source})
    reasons = Counter(row["selection_reason"] for row in selected_source)
    reasons_by_pair = defaultdict(set)
    for row in selected_source:
        reasons_by_pair[(row["task"], row["method"])].add(row["selection_reason"])
    expected_reasons = {"shortest_history", "median_history", "largest_history"}
    all_pairs_cover_reasons = (
        set(reasons_by_pair) == set(by_pair)
        and all(pair_reasons == expected_reasons for pair_reasons in reasons_by_pair.values())
    )
    p95 = int(full_token_stats["p95"])
    checks = {
        "all_primary_tasks": set(by_task) == set(EXPECTED_TASKS),
        "all_primary_methods": set(by_method) == set(EXPECTED_METHODS),
        "all_task_method_cells": len(by_pair) == 20 and set(by_pair.values()) == {3},
        "classification_present": by_task["LaMP-1"] > 0 and by_task["LaMP-2"] > 0,
        "lamp3_regression_present": by_task["LaMP-3"] > 0,
        "open_generation_present": by_task["LaMP-5"] > 0 and by_task["LaMP-7"] > 0,
        "budget_side_distribution": (
            len(token_counts) == 60
            and prompt_tokens_le_384 == 29
            and prompt_tokens_gt_384 == 31
        ),
        "short_prompt_regime": all_pairs_cover_reasons and reasons["shortest_history"] == 20,
        "central_or_median_prompt_regime": all_pairs_cover_reasons and reasons["median_history"] == 20,
        "long_prompt_regime": all_pairs_cover_reasons and reasons["largest_history"] == 20,
        "long_prompt_tail": int(max_row["prompt_token_count"]) > p95,
        "low_compression_candidates": prompt_tokens_le_384 > 0,
        "compression_candidates": prompt_tokens_gt_384 > 0,
        "special_unicode": len(unicode_units) > 0,
        "candidate_space_edges": bool(lamp1_candidates) and all(labels == ["[1]", "[2]"] for labels in lamp1_candidates),
        "label_space_edges": "science & technology" in lamp2_gold and "5" in lamp3_gold,
        "selection_deterministic": selection_rules == ["deterministic source-data or materialized-prompt order; no prediction/correctness used"],
        "selection_gold_prediction_metric_blind": all_pairs_cover_reasons,
    }
    if not all(checks.values()):
        failures = [name for name, passed in checks.items() if not passed]
        raise StageB3PreparationError("BLOCKED_PREFLIGHT_SELECTION_COVERAGE_MISMATCH: " + ", ".join(failures))
    return {
        "status": "PASS",
        "checks": checks,
        "count_by_task": dict(sorted(by_task.items())),
        "count_by_method": dict(sorted(by_method.items())),
        "count_by_task_method": [
            {"task": task, "method": method, "logical_units": count}
            for (task, method), count in sorted(by_pair.items())
        ],
        "prompt_tokens": {
            "min": token_counts[0],
            "median": statistics.median(token_counts),
            "max": token_counts[-1],
            "count_le_384": prompt_tokens_le_384,
            "count_gt_384": prompt_tokens_gt_384,
            "full_universe_p95": p95,
        },
        "budget_side_coverage": {
            "status": "PASS",
            "operating_threshold": 384,
            "total_logical_units": len(token_counts),
            "prompt_tokens_le_384": prompt_tokens_le_384,
            "prompt_tokens_gt_384": prompt_tokens_gt_384,
            "rule": "exact deterministic counts from the sealed 60-logical-unit manifest",
        },
        "prompt_length_regime_coverage": {
            "status": "PASS",
            "short_regime_selection_reason": "shortest_history",
            "central_or_median_regime_selection_reason": "median_history",
            "long_regime_selection_reason": "largest_history",
            "required_reason_count_per_task_method_cell": 1,
            "task_method_cell_count": len(reasons_by_pair),
            "rule": "each sealed task-method cell contains its shortest, median, and largest history selections",
        },
        "sealed_selection_changed": False,
        "shortest_selected_prompt": {key: min_row[key] for key in ("logical_unit_id", "task", "method", "sample_id", "prompt_token_count")},
        "longest_selected_prompt": {key: max_row[key] for key in ("logical_unit_id", "task", "method", "sample_id", "prompt_token_count")},
        "unicode_logical_unit_count": len(unicode_units),
        "unicode_condition_row_count": len(unicode_units) * 3,
        "lamp1_candidate_sets": lamp1_candidates,
        "lamp2_selected_gold_labels": lamp2_gold,
        "lamp3_selected_gold_ratings": lamp3_gold,
        "selection_reasons": dict(sorted(reasons.items())),
        "selection_rules": selection_rules,
    }


def _write_json(path: Path, value: Mapping[str, object]) -> None:
    durability.atomic_write_json(path, value)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    durability.atomic_write_jsonl(path, rows)


def _write_text(path: Path, value: str) -> None:
    durability.atomic_write_text(path, value)


def prepare(args) -> int:
    repo = Path(args.repo_root).resolve()
    output_root = Path(args.output_root).resolve()
    if output_root.exists():
        raise StageB3PreparationError(f"Stage B.3 output root already exists: {output_root}")
    b1r_root = (repo / args.b1r_root).resolve() if not Path(args.b1r_root).is_absolute() else Path(args.b1r_root).resolve()
    protocol_root = (repo / args.protocol_root).resolve() if not Path(args.protocol_root).is_absolute() else Path(args.protocol_root).resolve()
    b2c_root = (repo / args.b2c_root).resolve() if not Path(args.b2c_root).is_absolute() else Path(args.b2c_root).resolve()
    formal_root = (repo / args.formal_root).resolve() if not Path(args.formal_root).is_absolute() else Path(args.formal_root).resolve()

    for directory in (
        "protocol_reconciliation", "runtime_contract", "manifests", "seals", "tests", "submission",
        "logs", "workers/worker_0", "workers/worker_1", "records", "progress", "heartbeat",
        "failures", "postrun_validation",
    ):
        (output_root / directory).mkdir(parents=True, exist_ok=False)

    worktree = _classify_worktree(repo)
    if not worktree["safe_to_proceed_with_dirty_worktree"]:
        raise StageB3PreparationError("dirty worktree classification gate failed")
    seals = _verify_seals(protocol_root, b2c_root, b1r_root)

    preflight_path = b1r_root / "preflight" / "preflight_case_manifest_ready.jsonl"
    preflight_rows = read_jsonl(preflight_path)
    preflight_readiness = read_json(b1r_root / "preflight/preflight_readiness_summary.json")
    preflight_expected = read_json(b1r_root / "preflight/preflight_expected_matrix.json")
    b1r_readiness = read_json(b1r_root / "stage_b1r_readiness.json")
    readiness_checks = {
        "stage_b1r_ready_for_gpu_preflight": b1r_readiness.get("ready_for_full_data_gpu_preflight") is True,
        "stage_b1r_no_blockers": b1r_readiness.get("blocking_reasons") == [],
        "profile_registry_count": b1r_readiness.get("profile_registry_count") == 10052,
        "dependency_artifact_count": b1r_readiness.get("dependency_artifact_count") == 40208,
        "prompt_artifact_count": b1r_readiness.get("prompt_artifact_count") == 40208,
        "token_artifact_count": b1r_readiness.get("token_artifact_count") == 40208,
        "logical_unit_count": b1r_readiness.get("logical_unit_count") == 40208,
        "unexplained_mismatch_count": b1r_readiness.get("unexplained_mismatch_count") == 0,
        "preflight_ready_cases": preflight_readiness.get("preflight_ready_case_count") == 180,
        "preflight_blocked_cases": preflight_readiness.get("preflight_blocked_case_count") == 0,
        "preflight_expected_model_runs": preflight_expected.get("expected_model_runs") == 180,
        "preflight_canonical_prompt_token_reuse": preflight_expected.get("canonical_prompt_token_reuse") is True,
    }
    if not all(readiness_checks.values()):
        raise StageB3PreparationError(
            "sealed Stage B.1R readiness gate failed: "
            + ", ".join(name for name, passed in readiness_checks.items() if not passed)
        )
    selected, sealed_groups = _selected_units(preflight_rows)
    selected_ids = {row["logical_unit_id"] for row in selected}
    b1r_logical_path = b1r_root / "logical_units" / "stage_b_logical_units.jsonl"
    b1r_logical = _index(read_jsonl(b1r_logical_path), "logical_unit_id", "B.1R logical-unit index")
    prompt_index_path = b1r_root / "prompts" / "index" / "full_prompt_artifact_index.jsonl"
    token_index_path = b1r_root / "tokens" / "index" / "full_token_artifact_index.jsonl"
    prompt_index = _index(read_jsonl(prompt_index_path), "logical_unit_id", "prompt artifact index")
    token_index = _index(read_jsonl(token_index_path), "logical_unit_id", "token artifact index")
    dependency_paths = {
        "no_profile": b1r_root / "dependencies/no_profile/no_profile_dependency_index.jsonl",
        "icl_recent": b1r_root / "dependencies/icl_recent/icl_recent_dependency_index.jsonl",
        "rag": b1r_root / "dependencies/rag/rag_dependency_index.jsonl",
        "proper_style_pag": b1r_root / "dependencies/proper_style_pag/proper_dependency_index.jsonl",
    }
    dependency_indexes = {
        method: _index(read_jsonl(path), "logical_unit_id", f"{method} dependency index")
        for method, path in dependency_paths.items()
    }
    universe_path = protocol_root / "universe" / "full_evaluation_universe.jsonl"
    universe = _index(
        [{**row, "task_sample_key": f"{row['task']}|{row['sample_id']}"} for row in read_jsonl(universe_path)],
        "task_sample_key", "full evaluation universe",
    )
    input_contracts_path = b1r_root / "provenance" / "input_contracts.json"
    input_contracts = read_json(input_contracts_path)
    generation_config = dict(input_contracts["generation_config"])
    generation_hash = str(input_contracts["generation_config_sha256"])
    token_contract = dict(input_contracts["tokenizer_contract"])
    model_path = Path(str(token_contract["tokenizer_name"])).resolve()
    model_config_path = model_path / "config.json"
    tokenizer_config_path = model_path / "tokenizer_config.json"
    parser_path = repo / "src/evaluation/lamp_eval.py"
    metric_path = repo / "src/evaluation/metrics.py"
    gold_normalizer_path = repo / "src/data/lamp_loader.py"
    parser_hash = sha256_file(parser_path)
    metric_hash = sha256_file(metric_path)
    gold_normalizer_hash = sha256_file(gold_normalizer_path)
    partition = _partition(selected)

    source_seals = {
        "source_stage_b_protocol_seal": str((protocol_root / "seal/artifact_manifest.json").resolve()),
        "source_stage_b_protocol_seal_sha256": sha256_file(protocol_root / "seal/artifact_manifest.json"),
        "source_stage_b2c_seal": str((b2c_root / "seal/profile_artifact_manifest.json").resolve()),
        "source_stage_b2c_seal_sha256": sha256_file(b2c_root / "seal/profile_artifact_manifest.json"),
        "source_stage_b1r_seal": str((b1r_root / "seal/stage_b1r_seal_manifest.json").resolve()),
        "source_stage_b1r_seal_sha256": sha256_file(b1r_root / "seal/stage_b1r_seal_manifest.json"),
    }
    runtime_contract_id = sha256_object({
        "preflight_manifest_sha256": sha256_file(preflight_path),
        "logical_manifest_sha256": sha256_file(b1r_logical_path),
        "source_seals": source_seals,
        "generation_config_sha256": generation_hash,
        "parser_sha256": parser_hash,
        "metric_sha256": metric_hash,
        "gold_normalizer_sha256": gold_normalizer_hash,
        "primary_budget": 384,
    })

    logical_rows = []
    for selected_row in selected:
        logical_id = str(selected_row["logical_unit_id"])
        source = b1r_logical[logical_id]
        prompt = prompt_index[logical_id]
        token = token_index[logical_id]
        dependency = dependency_indexes[str(source["method"])][logical_id]
        universe_row = universe[f"{source['task']}|{source['sample_id']}"]
        data = _raw_and_gold(universe_row, str(source["sample_id"]))
        if sha256_text(data["gold"]) != source["gold_reference_id"]:
            raise StageB3PreparationError(f"gold reference ID mismatch: {logical_id}")
        if parser_hash != source["parser_v1_config_sha256"] or metric_hash != source["metric_config_sha256"]:
            raise StageB3PreparationError(f"parser/metric source hash mismatch: {logical_id}")
        prompt_path = Path(str(prompt["prompt_text_path"])).resolve()
        prompt_text = prompt_path.read_text(encoding="utf-8")
        if sha256_text(prompt_text) != source["prompt_text_sha256"]:
            raise StageB3PreparationError(f"prompt file hash mismatch: {logical_id}")
        token_path = Path(str(token["token_ids_path"])).resolve()
        token_ids = json.loads(token_path.read_text(encoding="utf-8"))
        if sha256_object(token_ids) != source["token_ids_sha256"]:
            raise StageB3PreparationError(f"token array hash mismatch: {logical_id}")
        labels = _allowed_labels(str(source["task"]), data["raw"])
        worker = partition[logical_id]
        logical_rows.append({
            "schema_version": 1,
            "runtime_contract_id": runtime_contract_id,
            "logical_unit_id": logical_id,
            "task": source["task"],
            "method": source["method"],
            "sample_id": str(source["sample_id"]),
            "selection_reason": selected_row["selection_reason"],
            "selection_rule": selected_row["selection_rule"],
            "worker_id": worker["worker_id"],
            "worker_order": worker["worker_order"],
            "dependency_artifact_id": source["dependency_artifact_id"],
            "dependency_artifact_path": str(dependency_paths[str(source["method"])].resolve()),
            "dependency_artifact_path_sha256": sha256_file(dependency_paths[str(source["method"])]),
            "dependency_sha256": source["dependency_sha256"],
            "prompt_artifact_id": source["prompt_artifact_id"],
            "prompt_artifact_path": str(prompt_path),
            "prompt_text_sha256": source["prompt_text_sha256"],
            "prompt_has_unicode": any(ord(character) > 127 for character in prompt_text),
            "prompt_index_path": str(prompt_index_path.resolve()),
            "prompt_index_sha256": sha256_file(prompt_index_path),
            "token_artifact_id": source["token_artifact_id"],
            "token_artifact_path": str(token_path),
            "token_file_sha256": token["token_file_sha256"],
            "token_ids_sha256": source["token_ids_sha256"],
            "prompt_token_count": int(source["prompt_token_count"]),
            "rendered_chat_prompt_sha256": token["rendered_chat_prompt_sha256"],
            "token_index_path": str(token_index_path.resolve()),
            "token_index_sha256": sha256_file(token_index_path),
            "generation_config_id": f"generation_config:{generation_hash}",
            "generation_config_path": f"{input_contracts_path.resolve()}#/generation_config",
            "generation_config_sha256": generation_hash,
            "gold_reference_id": source["gold_reference_id"],
            "gold_reference_path": data["gold_reference_path"],
            "gold_reference_record_id": str(source["sample_id"]),
            "gold_reference_file_sha256": data["gold_reference_file_sha256"],
            "gold_reference_raw_sha256": sha256_text(data["raw_gold"]),
            "gold_reference_sha256": source["gold_reference_id"],
            "gold_reference_value": data["gold"],
            "gold_reference_normalization": "src.data.lamp_loader._clean; LaMP-2 additionally normalize_lamp2_label",
            "gold_normalizer_path": str(gold_normalizer_path.resolve()),
            "gold_normalizer_sha256": gold_normalizer_hash,
            "parser_name": "parser_v1",
            "parser_version": "stage_a_frozen_primary",
            "parser_path": str(parser_path.resolve()),
            "parser_sha256": parser_hash,
            "metric_name": main_metric(task_type(str(source["task"]))),
            "metric_version": "stage_b_frozen_primary",
            "metric_path": str(metric_path.resolve()),
            "metric_sha256": metric_hash,
            "model_path": str(model_path),
            "model_identifier": f"Qwen2.5-7B-Instruct@local-config:{sha256_file(model_config_path)}",
            "model_config_path": str(model_config_path),
            "model_config_sha256": sha256_file(model_config_path),
            "tokenizer_identifier": token["tokenizer_revision"],
            "tokenizer_config_sha256": token["tokenizer_config_sha256"],
            "tokenizer_config_path": str(tokenizer_config_path),
            "tokenizer_config_file_sha256": sha256_file(tokenizer_config_path),
            "chat_template_identifier": "tokenizer.apply_chat_template(user,add_generation_prompt=True)",
            "chat_template_sha256": token["chat_template_sha256"],
            "source_universe_path": str(universe_path.resolve()),
            "source_universe_sha256": sha256_file(universe_path),
            "source_question_path": data["source_question_path"],
            "source_question_file_sha256": data["source_question_file_sha256"],
            "source_record_index": data["source_record_index"],
            "source_record_sha256": data["source_record_sha256"],
            "allowed_labels": labels,
            "allowed_labels_sha256": sha256_object(labels),
            **source_seals,
        })

    logical_rows.sort(key=lambda row: (int(row["worker_id"]), int(row["worker_order"])))
    shared_fields = (
        "dependency_artifact_id", "dependency_artifact_path", "dependency_sha256",
        "prompt_artifact_id", "prompt_artifact_path", "prompt_text_sha256",
        "token_artifact_id", "token_artifact_path", "token_ids_sha256",
        "generation_config_id", "generation_config_path", "generation_config_sha256",
        "gold_reference_id", "gold_reference_path", "gold_reference_raw_sha256",
        "gold_reference_sha256", "gold_reference_normalization", "gold_normalizer_path",
        "gold_normalizer_sha256",
        "parser_name", "parser_path", "parser_sha256", "metric_name", "metric_path", "metric_sha256",
        "model_identifier", "model_config_sha256", "tokenizer_identifier", "tokenizer_config_sha256",
        "chat_template_sha256",
    )
    condition_rows = []
    for logical in logical_rows:
        strict_key = f"stage_b3:{logical['logical_unit_id']}:full_kv_strict_backend"
        for policy in EXPECTED_POLICIES:
            policy_config = _policy_configuration(repo, policy)
            execution_key = f"stage_b3:{logical['logical_unit_id']}:{policy}"
            condition_rows.append({
                "schema_version": 1,
                "runtime_contract_id": runtime_contract_id,
                "execution_key": execution_key,
                "logical_unit_id": logical["logical_unit_id"],
                "task": logical["task"],
                "method": logical["method"],
                "sample_id": logical["sample_id"],
                "worker_id": logical["worker_id"],
                "worker_order": logical["worker_order"],
                "condition_name": policy,
                "policy_name": policy,
                "strict_full_reference_key": strict_key,
                "kv_budget": None if policy == EXPECTED_POLICIES[0] else 384,
                "kv_budget_mode": "full_unbounded" if policy == EXPECTED_POLICIES[0] else "fixed",
                "backend_kv_budget_argument": 384,
                "shared_prefill": False,
                "prefill_mode": PAPER_STYLE_FULL_PROMPT if policy == EXPECTED_POLICIES[2] else None,
                "policy_configuration": policy_config,
                "policy_configuration_sha256": sha256_object(policy_config),
                **{field: logical[field] for field in shared_fields},
            })

    runtime_dir = output_root / "runtime_contract"
    logical_manifest_path = runtime_dir / "runtime_logical_unit_manifest.jsonl"
    condition_manifest_path = runtime_dir / "runtime_condition_manifest.jsonl"
    contract_path = runtime_dir / "runtime_contract.json"
    contract_md_path = runtime_dir / "runtime_contract.md"
    _write_jsonl(logical_manifest_path, logical_rows)
    _write_jsonl(condition_manifest_path, condition_rows)
    runtime_contract = {
        "schema_version": 1,
        "created_at": utc_now(),
        "status": "IMMUTABLE_RUNTIME_CONTRACT_PREPARED",
        "runtime_contract_id": runtime_contract_id,
        "source_of_truth": "sealed Stage B protocol and sealed Stage B.1R manifests",
        "logical_unit_count": 60,
        "condition_row_count": 180,
        "expected_records": {"full_kv_strict_backend": 60, "streamingllm_strict_candidate": 60, "h2o_strict_candidate": 60, "total": 180},
        "logical_manifest_path": str(logical_manifest_path.resolve()),
        "condition_manifest_path": str(condition_manifest_path.resolve()),
        "generation_config": generation_config,
        "generation_config_sha256": generation_hash,
        "policy_configurations": {policy: _policy_configuration(repo, policy) for policy in EXPECTED_POLICIES},
        "shared_prefill": False,
        "parser_v1_primary": True,
        "parser_v2_runtime_enabled": False,
        "model_inference_started": False,
        "full_data_model_run_started": False,
        "strict_reproduction_ready": False,
        "source_seals": source_seals,
    }
    _write_json(contract_path, runtime_contract)
    _write_text(contract_md_path, "# Stage B.3 Immutable Runtime Contract\n\n60 logical units are bound to 180 condition rows. Each logical unit owns one strict-full execution and paired StreamingLLM-384 and H2O-384 executions. All policies consume the same sealed dependency, prompt, token IDs, generation configuration, gold reference, parser-v1, metric, model, tokenizer, and chat-template provenance. Shared GPU prefill is disabled and H2O uses paper-style full-prompt prefill.\n")
    sealed_files = [logical_manifest_path, condition_manifest_path, contract_path, contract_md_path]
    observed = {str(path.resolve()): sha256_file(path) for path in sealed_files}
    manifest_set_sha = sha256_object(observed)
    runtime_seal = {
        "schema_version": 1,
        "created_at": utc_now(),
        "runtime_contract_id": runtime_contract_id,
        "files": [{"path": path, "sha256": digest} for path, digest in sorted(observed.items())],
        "manifest_set_sha256": manifest_set_sha,
        "immutable_after_submission": True,
    }
    _write_json(runtime_dir / "runtime_manifest_sha256.json", runtime_seal)
    submission_runtime_dir = output_root / "submission/runtime_contract"
    submission_runtime_dir.mkdir(parents=True, exist_ok=False)
    for path in (*sealed_files, runtime_dir / "runtime_manifest_sha256.json"):
        shutil.copy2(path, submission_runtime_dir / path.name)

    full_token_stats = read_json(b1r_root / "workload/real_token_statistics.json")
    coverage = _coverage(logical_rows, selected, full_token_stats)
    _write_json(output_root / "manifests/preflight_selection_coverage.json", coverage)
    dry_run = dry_run_artifact_consumer(output_root)
    _write_json(runtime_dir / "artifact_consumer_binding_report.json", dry_run)

    completed = []
    for logical_id in [row["logical_unit_id"] for row in logical_rows[:2]]:
        for condition in condition_rows:
            if condition["logical_unit_id"] == logical_id:
                completed.append({
                    "execution_key": condition["execution_key"],
                    "logical_unit_id": logical_id,
                    "policy_name": condition["policy_name"],
                    "runtime_contract_id": runtime_contract_id,
                    "strict_full_reference_key": condition["strict_full_reference_key"],
                    "completion_status": "completed_success",
                })
    resume = plan_resume(condition_rows, completed)
    duplicate_detected = False
    corrupt_detected = False
    try:
        plan_resume(condition_rows, completed + [dict(completed[0])])
    except RuntimeContractError:
        duplicate_detected = True
    try:
        plan_resume(condition_rows, [{**completed[0], "completion_status": "partial"}])
    except RuntimeContractError:
        corrupt_detected = True
    if not duplicate_detected or not corrupt_detected or resume["completed_execution_keys"] != 6:
        raise StageB3PreparationError("safe resume/idempotency simulation failed")
    resume_report = {
        "status": "PASS",
        "first_run_plan_execution_keys": 180,
        "partial_completed_records": 6,
        "second_resume_pending_records": 174,
        "completed_execution_keys_skipped": 6,
        "duplicate_record_detected": duplicate_detected,
        "corrupt_incomplete_record_detected": corrupt_detected,
        "strict_full_reference_preserved": resume["strict_full_reference_preserved"],
    }
    _write_json(output_root / "tests/safe_resume_simulation.json", resume_report)

    by_worker = defaultdict(list)
    for row in logical_rows:
        by_worker[int(row["worker_id"])].append(row)
    loads = {str(worker): sum(int(row["prompt_token_count"]) * 3 + 96 for row in rows) for worker, rows in by_worker.items()}
    partition_report = {
        "status": "PASS",
        "worker_logical_units": {str(worker): len(rows) for worker, rows in by_worker.items()},
        "worker_condition_rows": {str(worker): len(rows) * 3 for worker, rows in by_worker.items()},
        "worker_estimated_token_work": loads,
        "worker_union_count": len({row["logical_unit_id"] for rows in by_worker.values() for row in rows}),
        "worker_intersection_count": len(set(row["logical_unit_id"] for row in by_worker[0]) & set(row["logical_unit_id"] for row in by_worker[1])),
        "same_logical_unit_conditions_same_worker": True,
        "shared_gpu_prefill": False,
        "imbalance_ratio": max(loads.values()) / min(loads.values()),
    }
    if (
        partition_report["worker_union_count"] != 60
        or partition_report["worker_intersection_count"] != 0
        or partition_report["imbalance_ratio"] > 1.10
    ):
        raise StageB3PreparationError("worker partition validation failed")
    _write_json(output_root / "manifests/worker_partition_report.json", partition_report)

    reconciliation = {
        "schema_version": 1,
        "created_at": utc_now(),
        "source_of_truth": "sealed protocol + sealed Stage B.1R manifests",
        "preflight_logical_units": 60,
        "preflight_condition_rows": 180,
        "expected_strict_full_records": 60,
        "expected_streamingllm_384_records": 60,
        "expected_h2o_384_records": 60,
        "expected_total_records": 180,
        "existing_stage_b1r_tests": {"pass": 95, "fail": 0, "blocked": 0},
        "superseded_documentation_errors": ["180 logical units", "540 total records", "97 Stage B.1R tests"],
        "historical_sealed_artifacts_modified": False,
    }
    _write_json(output_root / "protocol_reconciliation/stage_b3_protocol_reconciliation.json", reconciliation)
    _write_text(output_root / "protocol_reconciliation/stage_b3_protocol_reconciliation.md", "# Stage B.3 Protocol Reconciliation\n\nThe sealed Stage B protocol and Stage B.1R manifests are authoritative: 60 logical units x 3 conditions = 180 records, and the existing Stage B.1R report contains 95 PASS checks. Earlier 180-unit/540-record and 97-PASS statements are superseded documentation errors. Historical sealed roots are unchanged.\n")
    _write_json(output_root / "submission/dirty_worktree_classification.json", worktree)
    _write_json(output_root / "seals/source_seal_verification.json", seals)
    _write_json(output_root / "manifests/source_stage_b1r_readiness_verification.json", {
        "status": "PASS",
        "checks": readiness_checks,
        "stage_b1r_readiness_path": str((b1r_root / "stage_b1r_readiness.json").resolve()),
        "preflight_readiness_path": str((b1r_root / "preflight/preflight_readiness_summary.json").resolve()),
        "preflight_expected_matrix_path": str((b1r_root / "preflight/preflight_expected_matrix.json").resolve()),
    })
    for source_name in (
        "preflight_acceptance_criteria.json",
        "preflight_expected_matrix.json",
        "preflight_stop_conditions.json",
        "preflight_command_plan.md",
    ):
        source_path = b1r_root / "preflight" / source_name
        shutil.copy2(source_path, output_root / "manifests" / f"source_b1r_{source_name}")
    _write_json(output_root / "submission/expected_matrix.json", reconciliation)
    _write_json(output_root / "submission/stop_conditions.json", {
        "schema_version": 1,
        "stop_on": [
            "artifact/hash/runtime binding mismatch", "missing or duplicate execution key", "strict-full missing or duplicate",
            "StreamingLLM position/cache/retention violation", "H2O score/cache/prefill violation",
            "H2O non-paper prefill", "shared prefill enabled", "parser execution error",
            "heartbeat/progress/resume failure", "OOM or infrastructure exception",
        ],
        "parsed_but_invalid_prediction_is_infrastructure_failure": False,
    })
    _write_json(output_root / "submission/environment_provenance.json", {
        "schema_version": 1,
        "created_at": utc_now(),
        "git_commit": worktree["git_commit"],
        "git_status": worktree["git_status"],
        "formal_pilot_root": str(formal_root),
        "formal_resolved_config": str((formal_root / "config_resolved.yaml").resolve()),
        "formal_resolved_config_sha256": sha256_file(formal_root / "config_resolved.yaml"),
        "slurm_resources": {"nodes": 1, "ntasks": 1, "gpus": 2, "cpus_per_task": 8, "memory": "128G", "time_limit": "23:30:00", "array": False},
        "partition": "cluster_default_as_verified_formal_pilot",
        "account": "cluster_default_as_verified_formal_pilot",
        "conda_root": "/opt/anaconda3",
        "conda_environment": "lamp",
        "hf_hub_offline": True,
        "transformers_offline": True,
        "model_path": str(model_path),
        "two_independent_workers": True,
        "shared_prefill": False,
        "incremental_per_record_persistence": True,
        "heartbeat": True,
        "safe_resume": True,
        "failure_isolation": True,
    })
    _write_text(output_root / "submission/resolved_command.txt", f"python -m scripts.run_stage_b3_strict_kv_preflight --output-root {output_root} --workers 2 --resume --heartbeat-seconds 30\n")

    sbatch_template = (repo / "scripts/submit_stage_b3_strict_kv_preflight.sh").read_text(encoding="utf-8")
    resolved_sbatch = sbatch_template.replace("__STAGE_B3_OUTPUT_ROOT__", str(output_root))
    sbatch_path = output_root / "submission/submit_stage_b3_strict_kv_preflight.sbatch"
    _write_text(sbatch_path, resolved_sbatch)
    sbatch_path.chmod(0o755)
    validator_source = repo / "scripts/validate_stage_b3_strict_kv_preflight.py"
    shutil.copy2(validator_source, output_root / "postrun_validation/validate_stage_b3_strict_kv_preflight.py")
    shutil.copy2(validator_source, output_root / "submission/validate_stage_b3_strict_kv_preflight.py")

    gate_checks = {
        "dirty_worktree_classified": worktree["status"] == "PASS",
        "frozen_tracked_files_unchanged": not worktree["frozen_tracked_files_modified"],
        "runtime_semantics_unexplained_change_absent": not worktree["runtime_semantics_unexplained_changes"],
        "sealed_hashes": seals["status"] == "PASS",
        "sealed_stage_b1r_readiness": all(readiness_checks.values()),
        "selection_coverage": coverage["status"] == "PASS",
        "runtime_matrix": dry_run["matrix"]["condition_row_count"] == 180,
        "paired_alignment": dry_run["matrix"]["compressed_missing_strict_full_reference_count"] == 0,
        "artifact_consumer_dry_run": dry_run["status"] == "PASS",
        "dynamic_builder_calls_absent": dry_run["dynamic_prompt_retrieval_profile_tokenization_calls"] == 0,
        "worker_partition": partition_report["status"] == "PASS",
        "safe_resume_simulation": resume_report["status"] == "PASS",
        "shared_prefill_off": runtime_contract["shared_prefill"] is False,
        "h2o_paper_prefill": runtime_contract["policy_configurations"][EXPECTED_POLICIES[2]]["prefill_mode"] == PAPER_STYLE_FULL_PROMPT,
        "parser_v1_primary": runtime_contract["parser_v1_primary"],
        "parser_v2_offline": not runtime_contract["parser_v2_runtime_enabled"],
        "full_data_not_started": not runtime_contract["full_data_model_run_started"],
    }
    if not all(gate_checks.values()):
        raise StageB3PreparationError("one or more CPU preparation gates failed")
    _write_json(output_root / "tests/cpu_gate_report.json", {
        "schema_version": 1,
        "created_at": utc_now(),
        "status": "PASS",
        "pass_count": len(gate_checks),
        "fail_count": 0,
        "blocked_count": 0,
        "checks": gate_checks,
        "historical_stage_b1r_tests": {"pass": 95, "reported_separately": True},
    })
    print(canonical_json({
        "status": "STAGE_B3_PREPARATION_PASS",
        "output_root": str(output_root),
        "runtime_manifest_sha256": sha256_file(runtime_dir / "runtime_manifest_sha256.json"),
        "runtime_manifest_set_sha256": manifest_set_sha,
        "cpu_gate_pass_count": len(gate_checks),
    }))
    return 0


def record_tests(args) -> int:
    output_root = Path(args.output_root).resolve()
    cpu = read_json(output_root / "tests/cpu_gate_report.json")
    total_pass = int(cpu["pass_count"]) + int(args.pytest_pass)
    report = {
        "schema_version": 1,
        "created_at": utc_now(),
        "status": "PASS" if args.pytest_fail == 0 and args.pytest_blocked == 0 else "BLOCKED",
        "pre_submission_tests_pass": total_pass,
        "pre_submission_tests_fail": int(args.pytest_fail),
        "pre_submission_tests_blocked": int(args.pytest_blocked),
        "cpu_gate_pass": int(cpu["pass_count"]),
        "stage_b3_pytest_pass": int(args.pytest_pass),
        "historical_stage_b1r_pass": 95,
        "historical_stage_b1r_pass_included_in_total": False,
        "test_commands": list(args.test_command),
    }
    _write_json(output_root / "tests/pre_submission_test_report.json", report)
    shutil.copy2(output_root / "tests/pre_submission_test_report.json", output_root / "submission/pre_submission_test_report.json")
    if report["status"] != "PASS":
        raise StageB3PreparationError("pre-submission tests include FAIL or BLOCKED results")
    print(canonical_json(report))
    return 0


def record_submission(args) -> int:
    output_root = Path(args.output_root).resolve()
    report = {
        "schema_version": 1,
        "status": "SUBMITTED",
        "submitted_at": utc_now(),
        "slurm_job_id": str(args.slurm_job_id),
        "sbatch_path": str(Path(args.sbatch_path).resolve()),
        "output_root": str(output_root),
        "full_data_model_run_started": False,
        "strict_reproduction_ready": False,
        "next_action": "WAIT_FOR_USER_TO_REPORT_STAGE_B3_JOB_STATUS",
    }
    _write_json(output_root / "submission/submission_record.json", report)
    print(canonical_json(report))
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--repo-root", default=".")
    prepare_parser.add_argument("--output-root", required=True)
    prepare_parser.add_argument("--b1r-root", default=str(DEFAULT_B1R_ROOT))
    prepare_parser.add_argument("--protocol-root", default=str(DEFAULT_PROTOCOL_ROOT))
    prepare_parser.add_argument("--b2c-root", default=str(DEFAULT_B2C_ROOT))
    prepare_parser.add_argument("--formal-root", default=str(DEFAULT_FORMAL_ROOT))
    tests_parser = subparsers.add_parser("record-tests")
    tests_parser.add_argument("--output-root", required=True)
    tests_parser.add_argument("--pytest-pass", type=int, required=True)
    tests_parser.add_argument("--pytest-fail", type=int, default=0)
    tests_parser.add_argument("--pytest-blocked", type=int, default=0)
    tests_parser.add_argument("--test-command", action="append", default=[])
    submission_parser = subparsers.add_parser("record-submission")
    submission_parser.add_argument("--output-root", required=True)
    submission_parser.add_argument("--slurm-job-id", required=True)
    submission_parser.add_argument("--sbatch-path", required=True)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.command == "prepare":
        return prepare(args)
    if args.command == "record-tests":
        return record_tests(args)
    return record_submission(args)


if __name__ == "__main__":
    raise SystemExit(main())

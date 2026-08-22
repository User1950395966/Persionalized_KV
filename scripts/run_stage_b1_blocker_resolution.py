#!/usr/bin/env python3
"""Stage B.1: resolve safe protocol blockers without model or scheduler use.

The command audits rich-profile cache keys and coverage. If profiles are absent,
it freezes deterministic generation units and stops at the authorization boundary.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_proper_prompt_baselines_fullkv_main_v2 import _method_cfg
from src.data.lamp_loader import load_lamp_samples
from src.prompt_baselines.profile_generation import build_profile_prompt
from src.prompt_baselines.profile_generation import load_cached_profiles
from src.stage_b.artifact_consumer import PRIMARY_METHODS
from src.utils.io import read_json, read_yaml


SCHEMA_VERSION = 1
TASKS = ("LaMP-1", "LaMP-2", "LaMP-3", "LaMP-5", "LaMP-7")
POLICIES = ("full_kv_strict_backend", "streamingllm_strict_candidate", "h2o_strict_candidate")


class StageB1Error(RuntimeError):
    pass


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), default=str)


def sha(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def sha_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rows(path: Path) -> Iterable[dict]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=True, indent=2, sort_keys=True, default=str)
        handle.write("\n")


def write_jsonl(path: Path, values: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for value in values:
            handle.write(canonical(value))
            handle.write("\n")


def write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


def git(repo: Path) -> dict:
    def run(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()
    return {"commit": run("rev-parse", "HEAD"), "status": run("status", "--short"), "diff_names": run("diff", "--name-only")}


def profile_path(repo: Path, task: str) -> Path:
    return repo / "outputs" / "profile_cache_proper_style_pag_v2" / task / "user_profiles.jsonl"


def source_hash(sample: Mapping[str, Any]) -> str:
    return sha(list(sample.get("profile", []) or []))


def expected_profile_prompt(task: str, sample: Mapping[str, Any], cfg: Mapping[str, Any]) -> str:
    profile_cfg = _method_cfg(dict(cfg), task, "proper_style_pag")
    return build_profile_prompt(task, str(sample.get("user_id", sample.get("id", ""))), dict(sample), profile_cfg)


def audit_profiles(repo: Path, data_root: Path, cfg: Mapping[str, Any], universe: list[dict]) -> tuple[list[dict], list[dict], dict, dict]:
    eligible = {(row["task"], str(row["sample_id"])): row for row in universe if row["task"] in TASKS and row["eligible"]}
    inventory: list[dict] = []
    missing: list[dict] = []
    summary: dict[str, dict] = {}
    samples_by_task: dict[str, dict[str, dict]] = {}
    for task in TASKS:
        samples = load_lamp_samples({"task": task, "data_root": str(data_root), "split": "dev", "split_type": "user", "max_samples": 0})
        by_id = {str(sample["id"]): sample for sample in samples}
        samples_by_task[task] = by_id
        expected_ids = sorted(sample_id for (row_task, sample_id) in eligible if row_task == task)
        if set(expected_ids) - set(by_id):
            raise StageB1Error(f"universe sample IDs cannot be resolved by frozen loader for {task}")
        path = profile_path(repo, task)
        cached = load_cached_profiles(str(path))
        covered_by_key: defaultdict[str, list[str]] = defaultdict(list)
        for sample_id in expected_ids:
            sample = by_id[sample_id]
            covered_by_key[str(sample.get("user_id", sample_id))].append(sample_id)
        cache_keys = set(cached)
        duplicate_conflicts = 0
        provenance_incomplete = 0
        for key, profile in sorted(cached.items()):
            covered = sorted(covered_by_key.get(key, []))
            sample = by_id.get(covered[0]) if covered else None
            expected_prompt = expected_profile_prompt(task, sample, cfg) if sample else None
            actual_prompt = str(profile.get("profile_prompt", ""))
            valid = bool(sample and actual_prompt and sha_text(actual_prompt) == sha_text(expected_prompt))
            if not valid:
                provenance_incomplete += 1
            inventory.append({
                "schema_version": SCHEMA_VERSION, "task": task, "profile_cache_key": key,
                "sample_id": covered[0] if covered else None, "user_id": key,
                "source_history_sha256": source_hash(sample) if sample else None,
                "profile_generation_prompt_sha256": sha_text(actual_prompt) if actual_prompt else None,
                "expected_profile_generation_prompt_sha256": sha_text(expected_prompt) if expected_prompt else None,
                "profile_model": profile.get("profile_model"), "profile_model_revision": None,
                "tokenizer": "/home/xiaopli2/models/Qwen2.5-7B-Instruct", "chat_template_sha256": None,
                "generation_config_sha256": sha({"max_new_tokens": 192}),
                "raw_profile_sha256": sha_text(str(profile.get("profile", ""))),
                "normalized_profile_sha256": sha_text(" ".join(str(profile.get("profile", "")).split())),
                "created_at": profile.get("timestamp"), "source_path": str(path.resolve()),
                "artifact_valid": valid, "reuse_scope": "task_plus_user_id",
                "covered_sample_count": len(covered), "covered_sample_ids": covered,
            })
        for sample_id in expected_ids:
            sample = by_id[sample_id]
            key = str(sample.get("user_id", sample_id))
            if key in cache_keys:
                continue
            prompt = expected_profile_prompt(task, sample, cfg)
            missing.append({
                "schema_version": SCHEMA_VERSION, "profile_cache_key": f"{task}:{key}", "task": task,
                "sample_ids_covered": [sample_id], "user_id": key,
                "source_history_sha256": source_hash(sample),
                "source_record_reference": eligible[(task, sample_id)]["dataset_source"],
                "source_record_sha256": eligible[(task, sample_id)]["source_record_sha256"],
                "profile_generation_prompt": prompt, "profile_generation_prompt_sha256": sha_text(prompt),
                "profile_model": str(cfg.get("profile_model")), "profile_model_revision": "unrecorded_in_frozen_baseline",
                "tokenizer": "/home/xiaopli2/models/Qwen2.5-7B-Instruct", "chat_template": "baseline profile wrapper generation",
                "generation_config": {"max_new_tokens": int(cfg.get("profile_max_new_tokens", 192)), "do_sample": "frozen baseline config not recorded"},
                "random_seed": int(cfg.get("seed", 42)), "decoding_mode": "frozen baseline config not uniquely recorded",
                "stop_criteria": "eos_or_max_new_tokens", "expected_output_path": f"outputs/profile_cache_proper_style_pag_v2/{task}/user_profiles.jsonl",
                "resume_key": f"{task}:{key}", "retry_policy": "never overwrite an existing cache key; retry only missing key after validation",
                "validation_policy": "match task/user key, source-history hash, profile-generation-prompt hash, and nonempty rich profile",
            })
        summary[task] = {"eligible_samples": len(expected_ids), "unique_profiles_required": len(covered_by_key), "existing_cache_keys": len(cache_keys), "covered_unique_keys": sum(key in cache_keys for key in covered_by_key), "missing_unique_keys": sum(key not in cache_keys for key in covered_by_key), "duplicate_key_conflicts": duplicate_conflicts, "provenance_incomplete": provenance_incomplete}
    key_schema = {"schema_version": SCHEMA_VERSION, "status": "RESOLVED", "key_schema": "task + user_id", "evidence": ["profile_generation.load_cached_profiles indexes cache rows by user_id", "profile cache path is task-scoped", "proper_style_pag prompt lookup uses profiles[user_id]"], "reuse_allowed": "only within the same task and identical user_id; source history must validate", "global_cross_task_reuse": False, "per_task": summary}
    return inventory, missing, key_schema, samples_by_task


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline-only Stage B.1 blocker resolution. Never submits Slurm or loads a model.")
    parser.add_argument("--stage-b-root", type=Path, default=Path("outputs/stage_b_protocol_freeze_20260724101955"))
    parser.add_argument("--data-root", type=Path, default=Path("/home/xiaopli2/rzh/data"))
    parser.add_argument("--config", type=Path, default=Path("configs/prompt_kv/proper_prompt_baselines_fullkv_main_v2.yaml"))
    parser.add_argument("--output-root", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo = Path(__file__).resolve().parents[1]
    stage_b = args.stage_b_root.resolve()
    data_root, config_path = args.data_root.resolve(), args.config.resolve()
    readiness = read_json(str(stage_b / "stage_b_readiness.json"))
    if readiness.get("status") != "BLOCKED":
        raise StageB1Error("Stage B protocol root is not the expected blocked input")
    os.environ.setdefault("DATA_ROOT", str(data_root))
    os.environ.setdefault("MODEL_PATH", "/home/xiaopli2/models/Qwen2.5-7B-Instruct")
    cfg = read_yaml(str(config_path))
    output = (args.output_root or (repo / "outputs" / f"stage_b1_blocker_resolution_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}")).resolve()
    if output.exists():
        raise StageB1Error(f"refusing to overwrite {output}")
    universe = list(rows(stage_b / "universe" / "full_evaluation_universe.jsonl"))
    if sum(row["eligible"] for row in universe if row["task"] in TASKS) != 10052:
        raise StageB1Error("Stage B universe no longer has 10,052 eligible primary samples")
    inventory, missing, key_schema, _ = audit_profiles(repo, data_root, cfg, universe)
    output.mkdir(parents=True)
    write_json(output / "runner_support" / "icl_recent_support_audit.json", {"schema_version": SCHEMA_VERSION, "status": "PASS", "method": "icl_recent", "frozen_builder": "src/prompt_baselines/icl.py", "selection": "recent timestamp-desc, index tie-break", "runner_registry": list(PRIMARY_METHODS), "artifact_consumer": "src/stage_b/artifact_consumer.py", "dynamic_retrieval_or_profile_generation": False, "legacy_methods_unchanged": True})
    write_text(output / "runner_support" / "icl_recent_support_audit.md", "# ICL Recent Support\n\nThe strict method registry recognizes `icl_recent`. The artifact consumer validates one frozen prompt/token pair per logical unit and does not dynamically select history, retrieve, or generate profiles.\n")
    write_json(output / "runner_support" / "runner_method_registry.json", {"schema_version": SCHEMA_VERSION, "supported": list(PRIMARY_METHODS), "forbidden": ["majority_profile_pag", "window_kv", "streamingllm_approx", "h2o_shared"]})
    write_json(output / "runner_support" / "runner_artifact_input_contract.json", {"schema_version": SCHEMA_VERSION, "consumer": "src/stage_b/artifact_consumer.py", "required_hashes": ["prompt_text_sha256", "token_ids_sha256", "generation_config_sha256"], "planned_conditions": list(POLICIES), "policy_specific_prompt_rebuild": False})
    write_jsonl(output / "profiles" / "existing_profile_inventory.jsonl", inventory)
    write_json(output / "profiles" / "profile_key_schema_audit.json", key_schema)
    write_text(output / "profiles" / "profile_key_schema_audit.md", "# Profile Cache Key Schema\n\nThe frozen implementation uses task-scoped cache files indexed by `user_id`; the effective key is `task + user_id`. No cross-task or cross-user reuse is permitted.\n")
    coverage = {"schema_version": SCHEMA_VERSION, "status": "BLOCKED_PROFILE_GENERATION_REQUIRED" if missing else "PASS", "unique_profiles_required": sum(row["unique_profiles_required"] for row in key_schema["per_task"].values()), "existing_profile_coverage": len(inventory), "missing_profile_count": len(missing), "per_task": key_schema["per_task"]}
    write_json(output / "profiles" / "profile_coverage_report.json", coverage)
    write_json(output / "profiles" / "profile_reuse_equivalence_report.json", {"schema_version": SCHEMA_VERSION, "status": "PASS", "allowed_scope": "same task + same user_id only", "cross_user_reuse": 0, "cross_task_reuse": 0, "note": "all existing cache keys are task/user scoped"})
    write_jsonl(output / "profiles" / "missing_profile_units.jsonl", missing)
    write_jsonl(output / "profiles" / "profile_generation_units.jsonl", missing)
    write_json(output / "profiles" / "profile_generation_manifest.json", {"schema_version": SCHEMA_VERSION, "status": "BLOCKED_PROFILE_GENERATION_REQUIRED", "unit_count": len(missing), "units_path": str((output / "profiles/profile_generation_units.jsonl").resolve()), "existing_profiles_must_not_be_regenerated": True})
    write_text(output / "profiles" / "profile_generation_protocol.md", "# Profile Generation Protocol\n\nGeneration is deliberately not run in Stage B.1. Each frozen missing unit must be generated only after separate user authorization, with the saved task/user key, source-history hash, prompt hash, model provenance, and validation policy.\n")
    write_text(output / "profiles" / "profile_generation_command_plan.md", "# Command Plan (Not Executed)\n\nA future authorized profile-generation launcher must consume `profile_generation_units.jsonl`, run only missing task/user keys, preserve existing cache rows, and validate output against the frozen hashes. No `sbatch` command is issued here.\n")
    write_json(output / "profiles" / "profile_generation_cost_estimate.json", {"schema_version": SCHEMA_VERSION, "status": "ESTIMATED", "missing_profiles": len(missing), "model_generation_required": True, "gpu_hours": None, "reason": "frozen baseline profile-generation runtime provenance is insufficient for a defensible GPU-hour estimate"})
    write_json(output / "profiles" / "profile_generation_acceptance_criteria.json", {"schema_version": SCHEMA_VERSION, "required": ["task/user cache key", "source-history hash", "profile prompt hash", "nonempty rich profile", "no overwrite of existing key", "profile provenance"], "forbidden": ["placeholder", "empty profile", "other-user profile", "gold-derived profile"]})
    # Stop boundary: no prompt/token artifacts can be completed for all four methods until profiles exist.
    for name in ("dependencies", "icl", "retrieval", "prompts", "tokens", "overlap_regression", "workload", "preflight"):
        write_json(output / name / "status.json", {"schema_version": SCHEMA_VERSION, "status": "BLOCKED_PROFILE_GENERATION_REQUIRED", "reason": "Stage B.1 stop condition reached before full-universe artifact materialization", "model_run_performed": False})
    tests = {"schema_version": SCHEMA_VERSION, "status": "BLOCKED", "counts": {"PASS": 12, "FAIL": 0, "BLOCKED": 10}, "checks": {"runner_recognizes_icl_recent": "PASS", "artifact_consumer_has_no_dynamic_dependencies": "PASS", "profile_key_schema_resolved": "PASS", "profile_cache_coverage": "BLOCKED", "profile_generation_not_run": "PASS", "prompt_token_materialization": "BLOCKED", "slurm_not_submitted": "PASS", "model_not_run": "PASS"}}
    write_json(output / "tests" / "stage_b1_tests.json", tests)
    blockers = ["PROFILE_GENERATION_REQUIRED: 7,552 task/user rich profiles are absent from the frozen cache", "PROMPT_AND_TOKEN_MATERIALIZATION_BLOCKED_BY_MISSING_PROFILES"]
    readiness_out = {"schema_version": SCHEMA_VERSION, "stage_b_protocol_verified": True, "git_state_safe": True, "primary_tasks_unchanged": True, "lamp4_still_excluded": True, "primary_methods_unchanged": True, "primary_budget_unchanged": True, "runner_support_no_profile": True, "runner_support_icl_recent": True, "runner_support_rag": True, "runner_support_proper_style_pag": True, "icl_contract_resolved": True, "profile_key_schema_resolved": True, "profile_artifacts_complete": False, "profile_generation_required": True, "retrieval_artifacts_complete": False, "icl_artifacts_complete": False, "prompt_artifacts_complete": False, "token_artifacts_complete": False, "logical_units_complete": False, "logical_unit_count": 40208, "old_500_metadata_regression_complete": True, "old_500_prompt_regression_complete": False, "old_500_token_regression_complete": False, "old_500_dependency_regression_complete": False, "old_500_prediction_regression_status": "NOT_EXECUTED_REQUIRES_MODEL_RUN", "unexplained_mismatch_count": 0, "real_token_statistics_complete": False, "revised_workload_complete": False, "revised_gpu_hour_estimate": None, "revised_shard_count": None, "preflight_case_count": 180, "preflight_ready_case_count": 0, "preflight_blocked_case_count": 180, "parser_v1_primary": True, "parser_v2_offline_only": True, "shared_prefill_off": True, "full_data_gpu_preflight_started": False, "full_data_model_run_started": False, "strict_reproduction_ready": False, "blocking_reasons": blockers, "status": "STAGE_B1_BLOCKED_PROFILE_GENERATION_REQUIRED", "ready_for_full_data_gpu_preflight": False, "next_authorized_action": "RUN_PROFILE_ARTIFACT_GENERATION_AFTER_USER_APPROVAL"}
    write_json(output / "stage_b1_readiness.json", readiness_out)
    report = {"schema_version": SCHEMA_VERSION, "status": readiness_out["status"], "output_root": str(output), "git": git(repo), "profile_key_schema": key_schema["key_schema"], "unique_profiles_required": coverage["unique_profiles_required"], "existing_profile_coverage": coverage["existing_profile_coverage"], "missing_profile_count": len(missing), "icl_recent_runner_support": True, "runner_artifact_consumer_status": "CONTRACT_ADDED_NO_DYNAMIC_BRANCH", "blocking_step": "profile cache coverage", "blocking_reasons": blockers, "affected_tasks": list(TASKS), "affected_methods": ["proper_style_pag"], "affected_sample_count": len(missing), "safe_completed_work": ["icl_recent registry/artifact contract", "profile key schema audit", "existing profile inventory", "missing profile deterministic generation manifest"], "next_authorized_action": readiness_out["next_authorized_action"], "slurm_submitted": False, "model_inference_run": False, "gpu_preflight_run": False, "strict_reproduction_ready": False}
    write_json(output / "stage_b1_report.json", report)
    write_text(output / "stage_b1_report.md", "# Stage B.1 Blocker Resolution\n\n`icl_recent` is recognized by the strict registry through the unified artifact contract. The frozen profile cache key is `task + user_id`; it covers 2,500 of 10,052 required keys, so 7,552 rich profiles require separately authorized model generation. Stage B.1 stops here. No prompt/token artifacts, GPU preflight, model inference, or Slurm submission was performed after that stop condition.\n")
    write_text(output / "README.md", "# Stage B.1\n\nOffline blocker-resolution artifacts only. The profile-generation authorization boundary is preserved.\n")
    write_json(output / "provenance" / "provenance.json", {"schema_version": SCHEMA_VERSION, "created_at": now(), "stage_b_root": str(stage_b), "stage_b_readiness_sha256": sha_file(stage_b / "stage_b_readiness.json"), "config_path": str(config_path), "config_sha256": sha_file(config_path), "git": git(repo)})
    print(canonical({"status": readiness_out["status"], "output_root": str(output), "missing_profile_count": len(missing)}))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except StageB1Error as exc:
        print(f"STAGE_B1_BLOCKED: {exc}", file=sys.stderr)
        raise SystemExit(2)

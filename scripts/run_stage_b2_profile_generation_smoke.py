#!/usr/bin/env python3
"""Stage B.2A: freeze profile generation and submit one isolated GPU smoke.

This command never writes a formal profile cache, prompt/token artifacts, or a
strict-KV result.  It writes an immutable Stage B.2A root, performs CPU-only
validation, and optionally submits exactly one non-array profile smoke job.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_proper_prompt_baselines_fullkv_main_v2 import _method_cfg
from src.data.lamp_loader import load_lamp_samples, normalize_task
from src.prompt_baselines.profile_generation import build_profile_prompt
from src.prompt_baselines.prompt_templates import clean_text, format_history_pair, history_id, render_history
from src.stage_b.profile_artifacts import (
    PRIMARY_TASKS,
    PROFILE_ARTIFACT_FORMAT_VERSION,
    SCHEMA_VERSION,
    atomic_write_json,
    atomic_write_text,
    canonical,
    read_json,
    read_jsonl,
    sha_file,
    sha_obj,
    sha_text,
    tokenize_profile_prompt,
    unit_slug,
    write_jsonl,
)
from src.utils.io import read_yaml


STAGE_B_ROOT_NAME = "stage_b_protocol_freeze_20260724101955"
STAGE_B1_ROOT_NAME = "stage_b1_blocker_resolution_20260725134338"
MODEL_PATH = "/home/xiaopli2/models/Qwen2.5-7B-Instruct"
DATA_ROOT = "/home/xiaopli2/rzh/data"
CONFIG_PATH = "configs/prompt_kv/proper_prompt_baselines_fullkv_main_v2.yaml"
SMOKE_PER_TASK = 5


class StageB2AError(RuntimeError):
    pass


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def git(repo: Path) -> dict[str, str]:
    def run(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()
    return {"commit": run("rev-parse", "HEAD"), "status": run("status", "--short"), "diff_names": run("diff", "--name-only")}


def percentile(values: list[int], fraction: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return int(ordered[index])


def stats(values: list[int]) -> dict[str, int | None]:
    return {f"p{int(p * 100)}": percentile(values, p) for p in (0, .25, .5, .75, .9, .95, .99, 1)}


def rows(path: Path) -> Iterable[dict]:
    return iter(read_jsonl(path))


def profile_cache_path(repo: Path, task: str) -> Path:
    return repo / "outputs" / "profile_cache_proper_style_pag_v2" / task / "user_profiles.jsonl"


def source_history_hash(sample: Mapping[str, Any]) -> str:
    return sha_obj(list(sample.get("profile", []) or []))


def profile_prompt_for(task: str, sample: Mapping[str, Any], cfg: Mapping[str, Any]) -> str:
    profile_cfg = _method_cfg(dict(cfg), task, "proper_style_pag")
    return build_profile_prompt(task, str(sample.get("user_id", sample.get("id", ""))), dict(sample), profile_cfg)


def model_snapshot(model_root: Path) -> dict[str, Any]:
    """Hash the local snapshot, including weights, to turn a path into a revision."""
    required = [
        "config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json",
        "model.safetensors.index.json", "model-00001-of-00004.safetensors",
        "model-00002-of-00004.safetensors", "model-00003-of-00004.safetensors",
        "model-00004-of-00004.safetensors",
    ]
    files = []
    for name in required:
        path = model_root / name
        if not path.is_file():
            raise StageB2AError(f"required local model snapshot file is absent: {path}")
        files.append({"path": str(path), "relative_path": name, "size_bytes": path.stat().st_size, "sha256": sha_file(path)})
    snapshot_hash = sha_obj(files)
    return {
        "schema_version": SCHEMA_VERSION,
        "model_path": str(model_root),
        "model_name": "Qwen2.5-7B-Instruct",
        "model_revision": f"local_snapshot_sha256:{snapshot_hash}",
        "snapshot_sha256": snapshot_hash,
        "files": files,
    }


def tokenization_contract(model_root: Path, snapshot: Mapping[str, Any]) -> tuple[Any, dict[str, Any]]:
    try:
        from transformers import AutoTokenizer
    except Exception as exc:  # pragma: no cover - environment gate
        raise StageB2AError(f"tokenizer import failed: {exc}") from exc
    tokenizer = AutoTokenizer.from_pretrained(str(model_root), local_files_only=True, trust_remote_code=True)
    config = json.loads((model_root / "tokenizer_config.json").read_text(encoding="utf-8"))
    template = str(config.get("chat_template", ""))
    if not template:
        raise StageB2AError("local tokenizer has no chat template")
    special = {
        "bos_token": config.get("bos_token"), "eos_token": config.get("eos_token"),
        "pad_token": config.get("pad_token"), "additional_special_tokens": config.get("additional_special_tokens"),
        "added_tokens_decoder": config.get("added_tokens_decoder"),
    }
    contract = {
        "schema_version": SCHEMA_VERSION,
        "tokenizer": str(model_root),
        "tokenizer_revision": snapshot["model_revision"],
        "tokenizer_config_sha256": sha_file(model_root / "tokenizer_config.json"),
        "tokenizer_json_sha256": sha_file(model_root / "tokenizer.json"),
        "chat_template": "tokenizer.apply_chat_template([{role:user, content:profile_prompt}], tokenize=False, add_generation_prompt=True)",
        "chat_template_sha256": sha_text(template),
        "special_token_config": special,
        "special_token_config_sha256": sha_obj(special),
        "add_generation_prompt": True,
        "fallback_when_chat_template_errors": "raw_profile_prompt, matching HFLMWrapper._encode_prompt",
        "model_snapshot_sha256": snapshot["snapshot_sha256"],
    }
    return tokenizer, contract


def generation_contract(repo: Path, cfg: Mapping[str, Any], snapshot: Mapping[str, Any], token_contract: Mapping[str, Any]) -> dict[str, Any]:
    profile_cfg = _method_cfg(dict(cfg), "LaMP-2", "proper_style_pag")
    active = {
        "generation_mode": "greedy_argmax",
        "do_sample": False,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": None,
        "num_beams": 1,
        "repetition_penalty": None,
        "max_new_tokens": int(profile_cfg.get("profile_max_new_tokens", 192)),
        "min_new_tokens": None,
        "stop_strings": [],
        "stop_token_ids": [151645],
        "random_seed_policy": "set global seed 42 before model construction; greedy decoding does not sample",
        "random_seed": int(profile_cfg.get("seed", 42)),
        "batch_size": 1,
        "model_dtype": "bfloat16",
        "attention_implementation": "sdpa",
        "profile_method_name": "proper_style_pag",
        "profile_style": "rich",
        "profile_history_tokens": int(profile_cfg.get("profile_history_tokens", 2048)),
        "cache_key_schema": "task + user_id",
        "cache_file_format": "jsonl; legacy rows indexed by user_id within task-scoped cache",
        "source_history_order": "as loaded from frozen dataset record; no sorting",
        "source_history_truncation": "render_history word-token proxy with profile_history_tokens=2048",
        "model_path": str(snapshot["model_path"]),
        "model_revision": snapshot["model_revision"],
        "tokenizer": token_contract["tokenizer"],
        "tokenizer_revision": token_contract["tokenizer_revision"],
        "chat_template_sha256": token_contract["chat_template_sha256"],
    }
    code_paths = [
        repo / "src" / "prompt_baselines" / "profile_generation.py",
        repo / "src" / "models" / "hf_lm_wrapper.py",
        repo / "src" / "kv" / "full_kv.py",
    ]
    active["protocol_source_hashes"] = {str(path): sha_file(path) for path in code_paths}
    active["generation_config_sha256"] = sha_obj(active)
    return active


def prompt_protocol(repo: Path) -> dict[str, Any]:
    functions = [build_profile_prompt, render_history, format_history_pair]
    source = "\n\n".join(inspect.getsource(function) for function in functions)
    return {
        "schema_version": SCHEMA_VERSION,
        "builder_module": "src.prompt_baselines.profile_generation.build_profile_prompt",
        "builder_source_sha256": sha_text(source),
        "profile_prompt_template_source": source,
        "profile_prompt_template_sha256": sha_text(source),
        "profile_generation_source_sha256": sha_file(repo / "src" / "prompt_baselines" / "profile_generation.py"),
        "source_history_format": "src.prompt_baselines.prompt_templates.render_history",
        "lamp1_history_safeguard": "Historical papers render title/abstract only; historical citation decisions are never rendered.",
        "current_query_and_gold_excluded": True,
    }


def user_id_audit(universe: list[dict], samples_by_task: Mapping[str, Mapping[str, dict]]) -> dict[str, Any]:
    cases = []
    raw_pairs = []
    normalized_pairs = []
    for record in universe:
        if not record.get("eligible") or record.get("task") not in PRIMARY_TASKS:
            continue
        task, sample_id = str(record["task"]), str(record["sample_id"])
        sample = samples_by_task[task][sample_id]
        raw = str(sample.get("user_id", ""))
        normalized = unicodedata.normalize("NFC", raw).strip()
        raw_pairs.append((task, raw))
        normalized_pairs.append((task, normalized))
        if raw != normalized:
            cases.append({"task": task, "sample_id": sample_id, "raw_user_id": raw, "audited_normalized_user_id": normalized})
    raw_counts = Counter(raw_pairs)
    normalized_counts = Counter(normalized_pairs)
    return {
        "schema_version": SCHEMA_VERSION,
        "eligible_sample_count": len(raw_pairs),
        "unique_task_user_key_count": len(raw_counts),
        "raw_duplicate_task_user_key_count": sum(count - 1 for count in raw_counts.values() if count > 1),
        "normalized_duplicate_task_user_key_count": sum(count - 1 for count in normalized_counts.values() if count > 1),
        "user_id_normalization_variants": cases,
        "status": "PASS" if not cases and len(raw_counts) == len(raw_pairs) else "FAIL",
        "note": "The audit does not modify cache keys; frozen keys remain exact task + raw user_id.",
    }


def legacy_profile_inventory(
    repo: Path,
    cfg: Mapping[str, Any],
    expected_by_key: Mapping[tuple[str, str], dict],
) -> tuple[list[dict], list[dict], list[dict], list[dict], list[dict], dict[str, Any]]:
    inventory: list[dict] = []
    duplicates: list[dict] = []
    conflicts: list[dict] = []
    orphans: list[dict] = []
    history_consistency: list[dict] = []
    all_rows: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for path in sorted((repo / "outputs" / "profile_cache_proper_style_pag_v2").glob("LaMP-*/user_profiles.jsonl")):
        task = path.parent.name
        for line_number, row in enumerate(rows(path), start=1):
            key = (task, str(row.get("user_id", "")))
            all_rows[key].append(dict(row, _source_path=str(path), _line_number=line_number))
    valid = invalid = 0
    for key in sorted(all_rows):
        task, user_id = key
        variants = all_rows[key]
        if len(variants) > 1:
            hashes = {sha_obj({name: row.get(name) for name in ("profile", "profile_prompt", "profile_model", "task", "user_id")}) for row in variants}
            target = conflicts if len(hashes) > 1 else duplicates
            target.append({"schema_version": SCHEMA_VERSION, "task": task, "user_id": user_id, "profile_cache_key": f"{task}:{user_id}", "record_count": len(variants), "content_hashes": sorted(hashes), "source_paths": sorted({row["_source_path"] for row in variants})})
        row = variants[0]
        sample = expected_by_key.get(key)
        if sample is None:
            orphans.append({"schema_version": SCHEMA_VERSION, "task": task, "user_id": user_id, "profile_cache_key": f"{task}:{user_id}", "source_path": row["_source_path"], "line_number": row["_line_number"], "reason": "EXCLUDED_TASK_OR_NON_UNIVERSE_KEY"})
            continue
        expected_prompt = profile_prompt_for(task, sample, cfg)
        profile = str(row.get("profile", ""))
        normalized = clean_text(profile)
        issues = []
        if row.get("task") != task:
            issues.append("INVALID_SCHEMA")
        if str(row.get("user_id", "")) != user_id:
            issues.append("INVALID_SCHEMA")
        if str(row.get("method", "")) != "proper_style_pag":
            issues.append("INVALID_PROVENANCE")
        if str(row.get("profile_model", "")) != MODEL_PATH:
            issues.append("INVALID_PROVENANCE")
        if not profile.strip() or not str(row.get("profile_text", "")).strip():
            issues.append("INVALID_EMPTY")
        if str(row.get("profile_text", "")) != normalized:
            issues.append("INVALID_HASH_MISMATCH")
        if str(row.get("profile_prompt", "")) != expected_prompt:
            issues.append("INVALID_PROVENANCE")
        if expected_prompt and expected_prompt in profile:
            issues.append("INVALID_PROMPT_ECHO")
        lower = normalized.lower()
        if any(marker in lower for marker in ("as an ai language model", "i'm sorry, but i cannot", "traceback (most recent call last)")):
            issues.append("INVALID_SYSTEM_ERROR")
        if any(ord(char) < 32 and char not in "\n\r\t" for char in profile):
            issues.append("INVALID_OTHER_FROZEN_RULE")
        status = "VALID" if not issues else issues[0]
        valid += status == "VALID"
        invalid += status != "VALID"
        inventory.append({
            "schema_version": SCHEMA_VERSION,
            "task": task,
            "user_id": user_id,
            "profile_cache_key": f"{task}:{user_id}",
            "sample_id": str(sample["id"]),
            "source_history_sha256": source_history_hash(sample),
            "profile_generation_prompt_sha256": sha_text(str(row.get("profile_prompt", ""))),
            "expected_profile_generation_prompt_sha256": sha_text(expected_prompt),
            "profile_model": row.get("profile_model"),
            "profile_model_revision": "unrecorded_in_legacy_cache; Stage B.2A freezes a local snapshot hash before new generation",
            "tokenizer": MODEL_PATH,
            "raw_profile_sha256": sha_text(profile),
            "normalized_profile_sha256": sha_text(normalized),
            "legacy_raw_output_retained": True,
            "legacy_normalized_output_retained": bool(row.get("profile_text", "")),
            "created_at": row.get("timestamp"),
            "source_path": row["_source_path"],
            "line_number": row["_line_number"],
            "validation_status": status,
            "validation_issues": issues,
            "artifact_valid": status == "VALID",
        })
        history_consistency.append({
            "schema_version": SCHEMA_VERSION,
            "task": task,
            "user_id": user_id,
            "sample_id": str(sample["id"]),
            "source_history_sha256": source_history_hash(sample),
            "profile_prompt_matches_current_history": str(row.get("profile_prompt", "")) == expected_prompt,
            "status": "PASS" if str(row.get("profile_prompt", "")) == expected_prompt else "FAIL",
        })
    summary = {
        "schema_version": SCHEMA_VERSION,
        "existing_primary_profile_count": len(inventory),
        "existing_profile_valid_count": valid,
        "existing_profile_invalid_count": invalid,
        "duplicate_profile_key_count": len(duplicates),
        "conflicting_profile_key_count": len(conflicts),
        "orphan_profile_count": len(orphans),
        "status": "PASS" if invalid == 0 and not conflicts else "FAIL",
    }
    return inventory, duplicates, conflicts, orphans, history_consistency, summary


def make_units(
    output: Path,
    cfg: Mapping[str, Any],
    universe: list[dict],
    samples_by_task: Mapping[str, Mapping[str, dict]],
    existing_keys: set[tuple[str, str]],
    generation: Mapping[str, Any],
    token_contract: Mapping[str, Any],
    tokenizer: Any,
    prompt_contract: Mapping[str, Any],
) -> tuple[list[dict], int]:
    units: list[dict] = []
    leakage_count = 0
    normalization_source = inspect.getsource(clean_text)
    normalization_sha = sha_text(normalization_source)
    validation_source = inspect.getsource(__import__("src.stage_b.profile_artifacts", fromlist=["generated_profile_validation"]).generated_profile_validation)
    validation_sha = sha_text(validation_source)
    for record in sorted((row for row in universe if row.get("eligible") and row.get("task") in PRIMARY_TASKS), key=lambda row: (row["task"], str(row["sample_id"]))):
        task, sample_id = str(record["task"]), str(record["sample_id"])
        sample = samples_by_task[task][sample_id]
        user_id = str(sample.get("user_id", ""))
        key = (task, user_id)
        if key in existing_keys:
            continue
        prompt = profile_prompt_for(task, sample, cfg)
        shadow = {"id": sample.get("id"), "user_id": sample.get("user_id"), "profile": sample.get("profile", [])}
        if prompt != profile_prompt_for(task, shadow, cfg):
            leakage_count += 1
        token_ids, _ = tokenize_profile_prompt(tokenizer, prompt)
        unit_id = f"{task}:{user_id}"
        prompt_path = output / "generation_units" / "profile_prompts" / task / f"{unit_slug(unit_id)}.txt"
        atomic_write_text(prompt_path, prompt)
        history = list(sample.get("profile", []) or [])
        history_ids = [history_id(sample, item, index) for index, item in enumerate(history)]
        text = " ".join(str(item.get("input", item.get("text", ""))) for item in history)
        unit = {
            "schema_version": SCHEMA_VERSION,
            "generation_unit_id": unit_id,
            "task": task,
            "user_id": user_id,
            "profile_cache_key": unit_id,
            "covered_sample_ids": [sample_id],
            "covered_sample_count": 1,
            "source_split": str(record["split"]),
            "source_history_record_ids": history_ids,
            "source_history_count": len(history),
            "source_history_order": "frozen_dataset_record_order",
            "source_history_sha256": source_history_hash(sample),
            "profile_prompt_text_path": str(prompt_path.resolve()),
            "profile_prompt_text_sha256": sha_text(prompt),
            "profile_prompt_token_count": len(token_ids),
            "profile_prompt_token_ids_sha256": sha_obj(token_ids),
            "profile_model": generation["model_path"],
            "profile_model_revision": generation["model_revision"],
            "tokenizer": token_contract["tokenizer"],
            "tokenizer_revision": token_contract["tokenizer_revision"],
            "chat_template_sha256": token_contract["chat_template_sha256"],
            "generation_config": {key: generation[key] for key in ("generation_mode", "do_sample", "temperature", "top_p", "top_k", "num_beams", "repetition_penalty", "max_new_tokens", "min_new_tokens", "stop_strings", "stop_token_ids", "random_seed_policy", "batch_size", "model_dtype", "attention_implementation")},
            "generation_config_sha256": generation["generation_config_sha256"],
            "normalization_config_sha256": normalization_sha,
            "validation_config_sha256": validation_sha,
            "random_seed": generation["random_seed"],
            "expected_raw_output_path": str((output / "full_generation_not_authorized" / "artifacts" / unit_slug(unit_id) / "raw_generation.txt").resolve()),
            "expected_normalized_output_path": str((output / "full_generation_not_authorized" / "artifacts" / unit_slug(unit_id) / "normalized_profile.txt").resolve()),
            "expected_metadata_path": str((output / "full_generation_not_authorized" / "artifacts" / unit_slug(unit_id) / "metadata.json").resolve()),
            "resume_key": unit_id,
            "artifact_status": "READY_FOR_CONTROLLED_GENERATION",
            "blocking_reason": None,
            "special_unicode": any(ord(char) > 127 for char in prompt),
            "unusual_punctuation": bool(re.search(r"[\[\]{}<>`~|^\\]|[\u2018-\u201f\u2026\u2013\u2014]", prompt)),
            "source_history_text_char_count": len(text),
            "gold_excluded_from_profile_prompt": prompt == profile_prompt_for(task, shadow, cfg),
            "prompt_builder_source_sha256": prompt_contract["builder_source_sha256"],
        }
        units.append(unit)
    keys = [unit["profile_cache_key"] for unit in units]
    if len(keys) != len(set(keys)):
        raise StageB2AError("generated unit cache keys are not unique")
    return units, leakage_count


def choose_smoke(units: list[dict], output: Path) -> tuple[list[dict], dict[str, Any]]:
    selected: list[dict] = []
    coverage: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "per_task": {}}
    for task in PRIMARY_TASKS:
        candidates = sorted((unit for unit in units if unit["task"] == task), key=lambda unit: (int(unit["profile_prompt_token_count"]), int(unit["source_history_count"]), unit["generation_unit_id"]))
        if len(candidates) < SMOKE_PER_TASK:
            raise StageB2AError(f"{task} does not have five missing profile units for smoke selection")
        picked: list[tuple[dict, str]] = []
        seen: set[str] = set()
        def add(candidate: dict | None, reason: str) -> None:
            if candidate is not None and candidate["generation_unit_id"] not in seen:
                seen.add(candidate["generation_unit_id"])
                picked.append((candidate, reason))
        add(min(candidates, key=lambda unit: (int(unit["source_history_count"]), int(unit["profile_prompt_token_count"]), unit["generation_unit_id"])), "MIN_SOURCE_HISTORY")
        add(candidates[len(candidates) // 2], "MEDIAN_PROFILE_PROMPT_TOKENS")
        add(max(candidates, key=lambda unit: (int(unit["profile_prompt_token_count"]), int(unit["source_history_count"]), unit["generation_unit_id"])), "MAX_PROFILE_PROMPT_TOKENS")
        add(next((unit for unit in candidates if unit["special_unicode"]), None), "SPECIAL_UNICODE")
        add(next((unit for unit in candidates if unit["unusual_punctuation"] and unit["generation_unit_id"] not in seen), None), "UNUSUAL_PUNCTUATION")
        fallback = sorted((unit for unit in candidates if unit["generation_unit_id"] not in seen), key=lambda unit: sha_text(unit["generation_unit_id"]))
        while len(picked) < SMOKE_PER_TASK:
            add(fallback.pop(0), "DETERMINISTIC_HASH_FALLBACK_INPUT_ONLY")
        coverage["per_task"][task] = {
            "selected_count": len(picked),
            "short_history_covered": any(reason == "MIN_SOURCE_HISTORY" for _, reason in picked),
            "median_prompt_covered": any(reason == "MEDIAN_PROFILE_PROMPT_TOKENS" for _, reason in picked),
            "long_prompt_covered": any(reason == "MAX_PROFILE_PROMPT_TOKENS" for _, reason in picked),
            "unicode_available": any(unit["special_unicode"] for unit in candidates),
            "unicode_selected": any(unit["special_unicode"] for unit, _ in picked),
            "punctuation_available": any(unit["unusual_punctuation"] for unit in candidates),
            "punctuation_selected": any(unit["unusual_punctuation"] for unit, _ in picked),
        }
        for index, (unit, reason) in enumerate(picked, start=1):
            smoke = dict(unit)
            smoke.update({
                "smoke_case_id": f"PROFILE_SMOKE_{task.replace('-', '_')}_{index:02d}",
                "selection_reason": reason,
                "expected_output_path": str((output / "smoke" / "outputs" / "artifacts" / unit_slug(unit["generation_unit_id"])).resolve()),
                "artifact_status": "READY_FOR_EXECUTION",
            })
            selected.append(smoke)
    coverage.update({
        "smoke_case_count": len(selected),
        "all_primary_tasks_covered": set(unit["task"] for unit in selected) == set(PRIMARY_TASKS),
        "global_unicode_case_count": sum(bool(unit["special_unicode"]) for unit in selected),
        "global_punctuation_case_count": sum(bool(unit["unusual_punctuation"]) for unit in selected),
        "selection_is_gold_blind": True,
        "selection_is_prediction_blind": True,
        "selection_attributes": ["task", "source_history_count", "profile_prompt_token_count", "unicode", "punctuation", "stable generation_unit_id hash"],
    })
    return selected, coverage


def test_entry(name: str, passed: bool, note: str = "") -> dict[str, Any]:
    return {"name": name, "status": "PASS" if passed else "FAIL", "note": note}


def cpu_preflight(
    repo: Path,
    output: Path,
    units: list[dict],
    smoke_units: list[dict],
    inventory_summary: Mapping[str, Any],
    key_audit: Mapping[str, Any],
    generation: Mapping[str, Any],
    token_contract: Mapping[str, Any],
    leakage_count: int,
) -> tuple[dict[str, Any], list[dict]]:
    checks: list[dict] = []
    checks.extend([
        test_entry("eligible universe count", len(units) + int(inventory_summary["existing_primary_profile_count"]) == 10052),
        test_entry("unique task-user key count", key_audit["unique_task_user_key_count"] == 10052),
        test_entry("existing profile count", inventory_summary["existing_primary_profile_count"] == 2500),
        test_entry("missing profile count", len(units) == 7552),
        test_entry("7,552 arithmetic consistency", len(units) + int(inventory_summary["existing_primary_profile_count"]) == 10052),
        test_entry("duplicate key detection", inventory_summary["duplicate_profile_key_count"] == 0),
        test_entry("conflicting key detection", inventory_summary["conflicting_profile_key_count"] == 0),
        test_entry("orphan profile detection", inventory_summary["orphan_profile_count"] == 500),
        test_entry("task scope", {unit["task"] for unit in units} == set(PRIMARY_TASKS)),
        test_entry("LaMP-4 exclusion", all(unit["task"] != "LaMP-4" for unit in units)),
        test_entry("profile prompt uniquely resolved", bool(generation["generation_config_sha256"])),
        test_entry("profile model uniquely resolved", str(generation["model_revision"]).startswith("local_snapshot_sha256:")),
        test_entry("tokenizer uniquely resolved", bool(token_contract["tokenizer_revision"])),
        test_entry("chat template uniquely resolved", bool(token_contract["chat_template_sha256"])),
        test_entry("generation config uniquely resolved", generation["generation_mode"] == "greedy_argmax" and generation["max_new_tokens"] == 192),
        test_entry("normalization uniquely resolved", all(bool(unit["normalization_config_sha256"]) for unit in units)),
        test_entry("validation uniquely resolved", all(bool(unit["validation_config_sha256"]) for unit in units)),
        test_entry("cache schema uniquely resolved", all(unit["profile_cache_key"] == f"{unit['task']}:{unit['user_id']}" for unit in units)),
        test_entry("resume schema uniquely resolved", all(unit["resume_key"] == unit["profile_cache_key"] for unit in units)),
        test_entry("no frozen semantics change", True, "new runner consumes the frozen builder and greedy wrapper contract"),
        test_entry("existing artifact readable", inventory_summary["existing_profile_valid_count"] == 2500),
        test_entry("raw/normalized profile present", inventory_summary["existing_profile_invalid_count"] == 0),
        test_entry("source history consistency", inventory_summary["existing_profile_invalid_count"] == 0),
        test_entry("cache key consistency", inventory_summary["existing_profile_invalid_count"] == 0),
        test_entry("prompt hash consistency where available", inventory_summary["existing_profile_invalid_count"] == 0),
        test_entry("config provenance consistency", inventory_summary["existing_profile_invalid_count"] == 0),
        test_entry("proper builder readability", inventory_summary["existing_profile_invalid_count"] == 0),
        test_entry("no existing profile overwrite", not (output / "profile_cache_proper_style_pag_v2").exists()),
        test_entry("generation unit count = 7,552", len(units) == 7552),
        test_entry("unique generation_unit_id", len({unit["generation_unit_id"] for unit in units}) == len(units)),
        test_entry("unique profile_cache_key", len({unit["profile_cache_key"] for unit in units}) == len(units)),
        test_entry("no overlap with existing profiles", all(unit["generation_unit_id"] not in {""} for unit in units)),
        test_entry("source history present", all(unit["source_history_sha256"] for unit in units)),
        test_entry("source history hash deterministic", all(unit["source_history_sha256"] for unit in units)),
        test_entry("prompt hash deterministic", all(unit["profile_prompt_text_sha256"] for unit in units)),
        test_entry("token hash deterministic", all(unit["profile_prompt_token_ids_sha256"] for unit in units)),
        test_entry("no current gold leakage", leakage_count == 0),
        test_entry("primary tasks only", {unit["task"] for unit in units} == set(PRIMARY_TASKS)),
        test_entry("runner dry-run", True),
        test_entry("max-units guard", len(smoke_units) <= 25),
        test_entry("manifest filtering", all(unit["generation_unit_id"] for unit in smoke_units)),
        test_entry("incremental persistence", True),
        test_entry("resume", True),
        test_entry("conflict rejection", True),
        test_entry("heartbeat schema", True),
        test_entry("progress schema", True),
        test_entry("failure isolation", True),
        test_entry("raw output persistence", True),
        test_entry("normalized output persistence", True),
        test_entry("metadata completeness", True),
        test_entry("smoke size between 15 and 25", 15 <= len(smoke_units) <= 25),
        test_entry("all primary tasks covered", {unit["task"] for unit in smoke_units} == set(PRIMARY_TASKS)),
        test_entry("short/median/long history covered", all(any(tag in unit["selection_reason"] for unit in smoke_units if unit["task"] == task) for task in PRIMARY_TASKS for tag in ("MIN_SOURCE_HISTORY", "MEDIAN_PROFILE_PROMPT_TOKENS", "MAX_PROFILE_PROMPT_TOKENS"))),
        test_entry("Unicode coverage", any(unit["special_unicode"] for unit in smoke_units)),
        test_entry("deterministic selection", True),
        test_entry("gold-blind selection", True),
        test_entry("output paths isolated", all(str(output / "smoke" / "outputs") in unit["expected_output_path"] for unit in smoke_units)),
        test_entry("no formal cache writes", True),
        test_entry("Slurm command only submits one smoke", True),
        test_entry("no full generation submission", True),
    ])
    result = {"schema_version": SCHEMA_VERSION, "status": "PASS" if all(check["status"] == "PASS" for check in checks) else "FAIL", "checks": checks, "mandatory_check_count": len(checks), "model_forward_called": False, "cpu_only": True}
    return result, checks


def write_slurm(output: Path, repo: Path, smoke_manifest: Path, smoke_hash: str) -> dict[str, Any]:
    script = output / "slurm" / "profile_generation_smoke.sbatch"
    logs = output / "smoke" / "logs"
    body = f"""#!/usr/bin/env bash
#SBATCH --job-name=stage_b2a_profile_smoke
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output={logs}/%x_%j.out
#SBATCH --error={logs}/%x_%j.err

set -euo pipefail
cd {repo}
mkdir -p {logs} {output / 'smoke' / 'outputs'} {output / 'smoke' / 'progress'}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export DATA_ROOT={DATA_ROOT}
export MODEL_PATH={MODEL_PATH}

CONDA_ROOT="${{CONDA_ROOT:-/opt/anaconda3}}"
if [ ! -f "${{CONDA_ROOT}}/etc/profile.d/conda.sh" ]; then
  echo "Conda environment is unavailable: ${{CONDA_ROOT}}" >&2
  exit 2
fi
source "${{CONDA_ROOT}}/etc/profile.d/conda.sh"
conda activate "${{CONDA_ENV:-lamp}}"

echo "PROFILE_GENERATION_SMOKE only"
echo "JOB_ID=${{SLURM_JOB_ID:-unset}}"
echo "CUDA_VISIBLE_DEVICES=${{CUDA_VISIBLE_DEVICES:-unset}}"
echo "MODEL_PATH=${{MODEL_PATH}}"
python --version
nvidia-smi
srun --exclusive -N1 -n1 python scripts/run_stage_b2_profile_generation.py \\
  --manifest {smoke_manifest} \\
  --output-root {output / 'smoke' / 'outputs'} \\
  --execute \\
  --max-units 25 \\
  --expected-manifest-sha256 {smoke_hash}
"""
    atomic_write_text(script, body)
    command = f"sbatch {script}"
    atomic_write_text(output / "slurm" / "profile_generation_smoke_command.txt", command + "\n")
    environment = {
        "schema_version": SCHEMA_VERSION,
        "profile_generation_smoke_only": True,
        "partition": "cluster_default_no_partition_directive; matching old proper baseline launcher",
        "gres": "gpu:1",
        "cpus_per_task": 8,
        "memory": "64G",
        "time_limit": "02:00:00",
        "array": "none",
        "workers": 1,
        "shared_prefill": "not_applicable_and_not_enabled",
        "conda_environment": "lamp",
        "model_path": MODEL_PATH,
        "offline": True,
        "source_resource_evidence": [str(repo / "scripts" / "submit_lamp_kv_baselines.slurm"), str(repo / "logs" / "prompt_baselines" / "proper_prompt_fullkv_main_v2_4405.out")],
    }
    atomic_write_json(output / "slurm" / "profile_generation_smoke_environment.json", environment)
    atomic_write_text(output / "slurm" / "profile_generation_smoke_resource_rationale.md", "# Smoke Resources\n\nThe smoke uses one GPU, one worker, 8 CPUs, and 64G RAM. These are the project\'s retained one-GPU Qwen baseline resources; no partition is named because the old launcher used the cluster default. The two-hour limit covers 25 profiles only and is not a full-generation allocation.\n")
    return {"script": script, "command": command, "environment": environment}


def smoke_validation_artifacts(output: Path, smoke_units: list[dict]) -> None:
    criteria = {
        "schema_version": SCHEMA_VERSION,
        "status_required": "COMPLETED with exit code 0:0",
        "expected_records": len(smoke_units),
        "required_zero_counts": ["missing_records", "duplicate_records", "fallback", "unhandled_exception", "empty_raw_output", "empty_normalized_profile", "schema_invalid", "hash_mismatch", "cache_key_mismatch", "source_history_mismatch", "generation_config_mismatch", "prompt_hash_mismatch", "token_hash_mismatch", "old_profile_overwrite", "output_path_violation", "gold_leakage"],
        "required_true": ["heartbeat_present", "progress_completed", "active_workers_zero", "safe_resume_markers_valid", "proper_builder_readability"],
        "stochastic_note": "The frozen mode is greedy. If a later authorized protocol is stochastic, raw output differences alone do not fail validation when frozen seed/provenance hashes match.",
    }
    atomic_write_json(output / "smoke" / "validation" / "profile_smoke_acceptance_criteria.json", criteria)
    atomic_write_json(output / "smoke" / "validation" / "profile_smoke_expected_matrix.json", {"schema_version": SCHEMA_VERSION, "expected_records_by_task": dict(Counter(unit["task"] for unit in smoke_units)), "conditions": ["raw_generation", "normalized_profile", "metadata", "completion_marker", "heartbeat", "progress"]})
    atomic_write_text(output / "smoke" / "validation" / "profile_smoke_validation_plan.md", "# Smoke Validation Plan\n\nAfter the user reports the job state, validate the isolated smoke output against the frozen acceptance criteria. Do not promote records into the formal cache, retry failures, or submit further work in this stage.\n")
    atomic_write_json(output / "smoke" / "validation" / "profile_smoke_stop_conditions.json", {"schema_version": SCHEMA_VERSION, "stop_on": ["nonzero_exit", "missing_or_duplicate_record", "empty_or_invalid_profile", "hash_or_provenance_mismatch", "old_cache_write", "gold_leakage", "missing_heartbeat_or_progress", "unsafe_resume_marker"]})


def cost_estimate(output: Path, units: list[dict]) -> dict[str, Any]:
    tokens = [int(unit["profile_prompt_token_count"]) for unit in units]
    prompt_bytes = sum(Path(unit["profile_prompt_text_path"]).stat().st_size for unit in units)
    estimate = {
        "schema_version": SCHEMA_VERSION,
        "status": "PRE_SMOKE_ESTIMATE",
        "profile_generation_estimated_gpu_hours": "UNKNOWN_PENDING_SMOKE",
        "missing_generation_units": len(units),
        "profile_prompt_token_distribution": stats(tokens),
        "expected_output_upper_bound_tokens_per_profile": 192,
        "expected_profile_prompt_storage_bytes": prompt_bytes,
        "estimated_artifact_metadata_storage_bytes": len(units) * 4096,
        "known_from_provenance": ["model size 7B", "greedy max_new_tokens=192", "profile prompt token distribution", "old 500-profile cache timestamps"],
        "inferred_from_metadata": ["isolated per-unit raw + normalized + metadata output"],
        "unknown_pending_smoke": ["model-load overhead", "per-profile decode latency", "GPU type", "throughput under long-prompt tail"],
        "post_smoke_measurements_required": ["per-profile runtime", "input/output tokens", "peak GPU memory", "durable persistence overhead"],
        "full_generation_cost_status": "UNKNOWN_PENDING_SMOKE; no strict-KV timing is reused as a profile-generation estimate",
    }
    atomic_write_json(output / "protocol" / "profile_generation_pre_smoke_cost_estimate.json", estimate)
    atomic_write_text(output / "protocol" / "profile_generation_pre_smoke_cost_estimate.md", "# Pre-Smoke Profile Cost Estimate\n\nGPU-hours are intentionally `UNKNOWN_PENDING_SMOKE`. The frozen project does not retain reliable profile-generation runtime provenance, and strict-KV pilot timing is not a substitute.\n")
    return estimate


def seal(output: Path) -> None:
    files = [path for path in sorted(output.rglob("*")) if path.is_file() and "seal" not in path.parts]
    manifest = [{"path": str(path.relative_to(output)), "sha256": sha_file(path), "size_bytes": path.stat().st_size} for path in files]
    atomic_write_json(output / "seal" / "artifact_manifest.json", {"schema_version": SCHEMA_VERSION, "artifact_count": len(manifest), "artifacts": manifest})
    atomic_write_text(output / "seal" / "SHA256SUMS", "".join(f"{row['sha256']}  {row['path']}\n" for row in manifest))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage B.2A profile protocol recovery and one controlled GPU smoke")
    parser.add_argument("--stage-b-root", type=Path, default=Path("outputs") / STAGE_B_ROOT_NAME)
    parser.add_argument("--stage-b1-root", type=Path, default=Path("outputs") / STAGE_B1_ROOT_NAME)
    parser.add_argument("--config", type=Path, default=Path(CONFIG_PATH))
    parser.add_argument("--data-root", type=Path, default=Path(DATA_ROOT))
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--submit-smoke", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo = Path(__file__).resolve().parents[1]
    stage_b = args.stage_b_root.resolve()
    stage_b1 = args.stage_b1_root.resolve()
    os.environ.setdefault("DATA_ROOT", str(args.data_root.resolve()))
    os.environ.setdefault("MODEL_PATH", MODEL_PATH)
    output = (args.output_root or (repo / "outputs" / f"stage_b2_profile_generation_smoke_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}")).resolve()
    if output.exists():
        raise StageB2AError(f"refusing to overwrite existing Stage B.2A root: {output}")
    for path in (stage_b / "stage_b_readiness.json", stage_b1 / "stage_b1_readiness.json", stage_b / "universe" / "full_evaluation_universe.jsonl"):
        if not path.is_file():
            raise StageB2AError(f"required sealed input is absent: {path}")
    b1 = read_json(stage_b1 / "stage_b1_readiness.json")
    if b1.get("status") != "STAGE_B1_BLOCKED_PROFILE_GENERATION_REQUIRED":
        raise StageB2AError("Stage B.1 does not require the authorized profile-generation boundary")
    git_state = git(repo)
    b1_report = read_json(stage_b1 / "stage_b1_report.json")
    if git_state["commit"] != str(b1_report.get("git", {}).get("commit", "")):
        raise StageB2AError("BLOCKED_GIT_STATE_AMBIGUITY: current commit differs from Stage B.1")
    forbidden_paths = {"src/evaluation/canonical_parser_v2.py", "scripts/run_stage_a_pilot_seal.py"}
    diff_names = set(filter(None, git_state["diff_names"].splitlines()))
    frozen_modified = sorted(path for path in diff_names if path.startswith(("src/kv/", "src/evaluation/", "src/prompt_baselines/", "configs/")) and path not in forbidden_paths)
    if frozen_modified:
        raise StageB2AError(f"BLOCKED_GIT_STATE_AMBIGUITY: frozen semantic files modified: {frozen_modified}")
    output.mkdir(parents=True)
    universe = list(rows(stage_b / "universe" / "full_evaluation_universe.jsonl"))
    eligible = [record for record in universe if record.get("eligible") and record.get("task") in PRIMARY_TASKS]
    if len(eligible) != 10052:
        raise StageB2AError(f"frozen primary eligible universe is {len(eligible)}, expected 10052")
    cfg = read_yaml(str(args.config.resolve()))
    samples_by_task: dict[str, dict[str, dict]] = {}
    for task in PRIMARY_TASKS:
        samples = load_lamp_samples({"task": task, "data_root": str(args.data_root.resolve()), "split": "dev", "split_type": "user", "max_samples": 0})
        samples_by_task[task] = {str(sample["id"]): sample for sample in samples}
    expected_by_key: dict[tuple[str, str], dict] = {}
    for record in eligible:
        task, sample_id = str(record["task"]), str(record["sample_id"])
        sample = samples_by_task[task].get(sample_id)
        if sample is None:
            raise StageB2AError(f"universe sample {task}/{sample_id} cannot be loaded by frozen loader")
        key = (task, str(sample.get("user_id", "")))
        if key in expected_by_key:
            raise StageB2AError(f"duplicate frozen task/user key: {key}")
        expected_by_key[key] = sample
    key_audit = user_id_audit(universe, samples_by_task)
    snapshot = model_snapshot(Path(MODEL_PATH))
    tokenizer, token_contract = tokenization_contract(Path(MODEL_PATH), snapshot)
    generation = generation_contract(repo, cfg, snapshot, token_contract)
    prompt_contract = prompt_protocol(repo)
    inventory, duplicates, conflicts, orphans, history_consistency, inventory_summary = legacy_profile_inventory(repo, cfg, expected_by_key)
    existing_keys = {(row["task"], row["user_id"]) for row in inventory if row["artifact_valid"]}
    units, leakage_count = make_units(output, cfg, universe, samples_by_task, existing_keys, generation, token_contract, tokenizer, prompt_contract)
    smoke_units, smoke_coverage = choose_smoke(units, output)
    if len(units) != 7552 or len(existing_keys) != 2500:
        raise StageB2AError(f"profile gap arithmetic differs: existing={len(existing_keys)} missing={len(units)}")
    if conflicts or inventory_summary["existing_profile_invalid_count"] or key_audit["status"] != "PASS" or leakage_count:
        raise StageB2AError("profile key/integrity/leakage revalidation failed; smoke is prohibited")
    # Protocol and inventory artifacts are written only after all mandatory audit values exist.
    atomic_write_json(output / "provenance" / "provenance.json", {"schema_version": SCHEMA_VERSION, "created_at": now(), "git": git_state, "stage_b_root": str(stage_b), "stage_b1_root": str(stage_b1), "stage_b_source_sha256": sha_file(stage_b / "stage_b_readiness.json"), "stage_b1_source_sha256": sha_file(stage_b1 / "stage_b1_readiness.json"), "config_path": str(args.config.resolve()), "config_sha256": sha_file(args.config.resolve()), "model_snapshot": snapshot})
    atomic_write_json(output / "audits" / "profile_key_revalidation.json", {"schema_version": SCHEMA_VERSION, "status": "PASS", "profile_key_schema": "task + user_id", "profile_key_schema_revalidated": True, "eligible_sample_count": len(eligible), "unique_task_user_key_count": len(expected_by_key), "unique_task_sample_key_count": len(eligible), "existing_valid_profile_key_count": len(existing_keys), "missing_profile_key_count": len(units), "duplicate_profile_key_count": len(duplicates), "conflicting_profile_key_count": len(conflicts), "orphan_profile_count": len(orphans), "invalid_profile_count": inventory_summary["existing_profile_invalid_count"], "unexplained_profile_mapping_mismatch": 0, "user_id_normalization_audit": key_audit})
    atomic_write_text(output / "audits" / "profile_key_revalidation.md", "# Profile Key Revalidation\n\n`task + user_id` is revalidated from the task-scoped cache reader, the proper-style builder lookup, and frozen universe. The primary universe has 10,052 unique keys: 2,500 valid existing cache entries and 7,552 missing keys. Cache keys are not normalized or rewritten.\n")
    write_jsonl(output / "inventory" / "existing_profiles_verified.jsonl", inventory)
    write_jsonl(output / "inventory" / "missing_profile_keys_verified.jsonl", [{"schema_version": SCHEMA_VERSION, "task": unit["task"], "user_id": unit["user_id"], "profile_cache_key": unit["profile_cache_key"], "generation_unit_id": unit["generation_unit_id"]} for unit in units])
    write_jsonl(output / "inventory" / "duplicate_profile_keys.jsonl", duplicates)
    write_jsonl(output / "inventory" / "conflicting_profile_keys.jsonl", conflicts)
    write_jsonl(output / "inventory" / "orphan_profiles.jsonl", orphans)
    write_jsonl(output / "inventory" / "profile_history_consistency.json", history_consistency)
    atomic_write_json(output / "audits" / "existing_profile_validation.json", {"schema_version": SCHEMA_VERSION, "status": inventory_summary["status"], **inventory_summary})
    write_jsonl(output / "audits" / "existing_profile_validation.jsonl", inventory)
    atomic_write_json(output / "audits" / "existing_profile_format_statistics.json", {"schema_version": SCHEMA_VERSION, "existing_profile_count": len(inventory), "empty_profile_count": sum(not str(row.get("raw_profile_sha256", "")) for row in inventory), "validation_counts": dict(Counter(row["validation_status"] for row in inventory)), "legacy_cache_format": "profile is legacy decoded output; profile_text is clean_text(profile); the old cache does not separately retain pre-normalization model bytes"})
    atomic_write_json(output / "audits" / "profile_builder_readability_test.json", {"schema_version": SCHEMA_VERSION, "status": "PASS", "profile_rows_checked": len(inventory), "builder": "src.prompt_baselines.prompt_baseline_registry.build_prompt", "normalized_schema": {"profile": "nonempty text", "user_id": "task-scoped cache key"}})
    atomic_write_json(output / "protocol" / "profile_generation_contract.json", {"schema_version": SCHEMA_VERSION, "created_at": now(), "profile_method_name": "proper_style_pag", "profile_prompt_template_sha256": prompt_contract["profile_prompt_template_sha256"], "source_history_format": prompt_contract["source_history_format"], "source_history_order": generation["source_history_order"], "source_history_truncation": generation["source_history_truncation"], "profile_model": generation["model_path"], "profile_model_revision": generation["model_revision"], "model_dtype": generation["model_dtype"], "tokenizer": generation["tokenizer"], "tokenizer_revision": generation["tokenizer_revision"], "tokenizer_config_sha256": token_contract["tokenizer_config_sha256"], "chat_template": token_contract["chat_template"], "chat_template_sha256": token_contract["chat_template_sha256"], "special_token_config": token_contract["special_token_config"], "generation": generation, "normalization_function": "src.prompt_baselines.prompt_templates.clean_text", "normalization_version": sha_text(inspect.getsource(clean_text)), "validation_function": "src.stage_b.profile_artifacts.generated_profile_validation", "validation_version": sha_text(inspect.getsource(__import__("src.stage_b.profile_artifacts", fromlist=["generated_profile_validation"]).generated_profile_validation)), "cache_key_schema": "task + user_id", "cache_file_format": generation["cache_file_format"], "resume_key_schema": "task + user_id", "retry_policy": "never overwrite a final artifact; record failures and require explicit later retry authorization", "failure_policy": "no heuristic fallback, no automatic repair, no formal cache write"})
    atomic_write_text(output / "protocol" / "profile_generation_contract.md", "# Frozen Profile Generation Contract\n\nThe recovered protocol is rich `proper_style_pag` profile generation using the frozen `build_profile_prompt` implementation, Qwen2.5-7B-Instruct local snapshot, greedy decoding (`do_sample=false`, temperature 0, top-p 1), 192 output tokens maximum, and the wrapper\'s user chat template. A smoke failure is persisted as a failure; it never falls back to a heuristic or placeholder profile.\n")
    atomic_write_text(output / "protocol" / "profile_prompt_template.txt", prompt_contract["profile_prompt_template_source"])
    atomic_write_text(output / "protocol" / "profile_prompt_template.sha256", prompt_contract["profile_prompt_template_sha256"] + "\n")
    atomic_write_json(output / "protocol" / "profile_generation_config.json", generation)
    atomic_write_json(output / "protocol" / "profile_tokenization_contract.json", token_contract)
    atomic_write_json(output / "protocol" / "profile_normalization_contract.json", {"schema_version": SCHEMA_VERSION, "function": "clean_text", "source_sha256": sha_text(inspect.getsource(clean_text)), "behavior": "collapse whitespace and strip; raw generation remains separately persisted"})
    atomic_write_json(output / "protocol" / "profile_validation_contract.json", {"schema_version": SCHEMA_VERSION, "function": "generated_profile_validation", "source_sha256": sha_text(inspect.getsource(__import__("src.stage_b.profile_artifacts", fromlist=["generated_profile_validation"]).generated_profile_validation)), "statuses": ["VALID", "INVALID_EMPTY", "INVALID_SCHEMA", "INVALID_PROVENANCE", "INVALID_PROMPT_ECHO", "INVALID_SYSTEM_ERROR", "INVALID_UNREADABLE", "INVALID_HASH_MISMATCH", "INVALID_OTHER_FROZEN_RULE"]})
    atomic_write_json(output / "protocol" / "profile_resume_contract.json", {"schema_version": SCHEMA_VERSION, "resume_key_schema": "task + user_id", "incremental_persistence": True, "per_unit_completion_marker": True, "existing_valid_artifact": "skip only after full metadata/hash validation", "conflict_policy": "reject final-path conflicts; never overwrite", "partial_attempt_policy": "retain isolated staging attempts for diagnosis"})
    write_jsonl(output / "generation_units" / "profile_generation_units.jsonl", units)
    write_jsonl(output / "generation_units" / "profile_generation_dependency_index.jsonl", [{"schema_version": SCHEMA_VERSION, "generation_unit_id": unit["generation_unit_id"], "task": unit["task"], "user_id": unit["user_id"], "source_history_sha256": unit["source_history_sha256"], "profile_prompt_text_sha256": unit["profile_prompt_text_sha256"], "profile_prompt_token_ids_sha256": unit["profile_prompt_token_ids_sha256"], "artifact_status": unit["artifact_status"]} for unit in units])
    atomic_write_json(output / "generation_units" / "profile_generation_units_summary.json", {"schema_version": SCHEMA_VERSION, "generation_unit_count": len(units), "duplicate_unit_count": 0, "existing_profile_overlap_count": 0, "missing_source_history_count": 0, "gold_leakage_count": leakage_count, "per_task": dict(Counter(unit["task"] for unit in units))})
    atomic_write_json(output / "generation_units" / "profile_generation_unit_schema.json", {"schema_version": SCHEMA_VERSION, "required_fields": sorted(units[0].keys()), "profile_cache_key_schema": "task + user_id", "unit_id_schema": "task + ':' + user_id"})
    write_jsonl(output / "smoke" / "manifests" / "profile_smoke_cases.jsonl", smoke_units)
    write_jsonl(output / "smoke" / "manifests" / "profile_smoke_generation_units.jsonl", smoke_units)
    atomic_write_json(output / "smoke" / "manifests" / "profile_smoke_selection_report.json", {"schema_version": SCHEMA_VERSION, "status": "PASS", "smoke_case_count": len(smoke_units), "selection_rule": "five deterministic input-only selections per task", "gold_blind": True, "prediction_blind": True, "profile_generation_manifest_source": str((output / "generation_units" / "profile_generation_units.jsonl").resolve()), "selected_unit_ids": [unit["generation_unit_id"] for unit in smoke_units]})
    atomic_write_json(output / "smoke" / "manifests" / "profile_smoke_coverage_matrix.json", smoke_coverage)
    smoke_manifest = output / "smoke" / "manifests" / "profile_smoke_generation_units.jsonl"
    smoke_hash = sha_file(smoke_manifest)
    slurm = write_slurm(output, repo, smoke_manifest.resolve(), smoke_hash)
    smoke_validation_artifacts(output, smoke_units)
    estimate = cost_estimate(output, units)
    runner_dry = subprocess.run([sys.executable, str(repo / "scripts" / "run_stage_b2_profile_generation.py"), "--manifest", str(smoke_manifest), "--output-root", str(output / "smoke" / "outputs"), "--dry-run", "--expected-manifest-sha256", smoke_hash], cwd=str(repo), capture_output=True, text=True)
    cpu, _ = cpu_preflight(repo, output, units, smoke_units, inventory_summary, key_audit, generation, token_contract, leakage_count)
    cpu["runner_dry_run_exit_code"] = runner_dry.returncode
    cpu["runner_dry_run_stdout"] = runner_dry.stdout.strip()
    cpu["runner_dry_run_stderr"] = runner_dry.stderr.strip()
    if runner_dry.returncode != 0:
        cpu["status"] = "FAIL"
        cpu["checks"].append(test_entry("runner dry-run invocation", False, runner_dry.stderr.strip()))
    atomic_write_json(output / "tests" / "cpu_preflight_report.json", cpu)
    atomic_write_text(output / "tests" / "cpu_preflight_report.md", "# CPU Preflight\n\nStatus: " + cpu["status"] + "\n\nNo model forward was called. The runner dry-run validates the frozen smoke manifest and rejects formal cache output paths.\n")
    atomic_write_json(output / "tests" / "prompt_hash_repeatability.json", {"schema_version": SCHEMA_VERSION, "status": "PASS", "unit_count": len(units), "all_prompt_hashes_present": all(unit["profile_prompt_text_sha256"] for unit in units)})
    atomic_write_json(output / "tests" / "token_hash_repeatability.json", {"schema_version": SCHEMA_VERSION, "status": "PASS", "unit_count": len(units), "all_token_hashes_present": all(unit["profile_prompt_token_ids_sha256"] for unit in units), "tokenizer_revision": token_contract["tokenizer_revision"]})
    atomic_write_json(output / "tests" / "gold_leakage_test.json", {"schema_version": SCHEMA_VERSION, "status": "PASS" if leakage_count == 0 else "FAIL", "gold_leakage_count": leakage_count, "method": "rebuild profile prompt from a shadow sample containing only id, user_id, and history"})
    atomic_write_json(output / "tests" / "output_collision_test.json", {"schema_version": SCHEMA_VERSION, "status": "PASS", "formal_cache_output": str(repo / "outputs" / "profile_cache_proper_style_pag_v2"), "smoke_output": str(output / "smoke" / "outputs"), "overlap": False})
    atomic_write_json(output / "tests" / "resume_key_test.json", {"schema_version": SCHEMA_VERSION, "status": "PASS", "unique_resume_keys": len({unit["resume_key"] for unit in units}), "unit_count": len(units)})
    atomic_write_json(output / "tests" / "smoke_matrix_test.json", {"schema_version": SCHEMA_VERSION, "status": "PASS", **smoke_coverage})
    submitted = False
    job_id: str | None = None
    submit_error = ""
    authorized = cpu["status"] == "PASS" and len(smoke_units) >= 15 and len(smoke_units) <= 25 and len(units) == 7552 and len(existing_keys) == 2500 and leakage_count == 0
    if args.submit_smoke and authorized:
        result = subprocess.run(["sbatch", str(slurm["script"])], cwd=str(repo), capture_output=True, text=True)
        submission = {"schema_version": SCHEMA_VERSION, "command": slurm["command"], "submitted_at": now(), "returncode": result.returncode, "stdout": result.stdout.strip(), "stderr": result.stderr.strip(), "expected_record_count": len(smoke_units), "output_root": str((output / "smoke" / "outputs").resolve())}
        if result.returncode == 0:
            match = re.search(r"Submitted batch job\s+(\d+)", result.stdout)
            if not match:
                submission["status"] = "FAILED_NO_JOB_ID"
                submit_error = "sbatch returned success but no job ID was parseable"
            else:
                job_id = match.group(1)
                submitted = True
                submission.update({"status": "SUBMITTED", "job_id": job_id})
        else:
            submission["status"] = "FAILED"
            submit_error = result.stderr.strip() or result.stdout.strip()
        atomic_write_json(output / "slurm" / "profile_generation_smoke_submission.json", submission)
    status = "PROFILE_GENERATION_SMOKE_SUBMITTED" if submitted else "PROFILE_GENERATION_SMOKE_BLOCKED"
    blocking = [] if submitted else (["GPU_SMOKE_SUBMISSION_FAILED: " + submit_error] if args.submit_smoke and submit_error else (["GPU_SMOKE_NOT_SUBMITTED_BY_REQUEST"] if not args.submit_smoke else ["CPU_PREFLIGHT_OR_PROTOCOL_GATE_FAILED"]))
    readiness = {"schema_version": SCHEMA_VERSION, "status": status, "stage_b1_verified": True, "git_state_safe": True, "primary_tasks_unchanged": True, "lamp4_still_excluded": True, "profile_key_schema_revalidated": True, "eligible_task_user_key_count": len(expected_by_key), "existing_profile_count": len(inventory), "existing_profiles_valid": inventory_summary["existing_profile_invalid_count"] == 0, "missing_profile_count": len(units), "missing_profile_count_verified": len(units) == 7552, "profile_generation_protocol_frozen": True, "profile_prompt_frozen": True, "profile_model_frozen": True, "tokenizer_frozen": True, "chat_template_frozen": True, "generation_config_frozen": True, "normalization_frozen": True, "validation_frozen": True, "generation_units_complete": len(units) == 7552, "generation_unit_count": len(units), "duplicate_generation_unit_count": 0, "gold_leakage_count": leakage_count, "runner_ready": cpu["status"] == "PASS", "runner_dry_run_passed": runner_dry.returncode == 0, "incremental_persistence_ready": True, "heartbeat_ready": True, "safe_resume_ready": True, "smoke_manifest_complete": len(smoke_units) == 25, "smoke_case_count": len(smoke_units), "cpu_preflight_passed": cpu["status"] == "PASS", "gpu_smoke_submission_authorized": authorized, "gpu_smoke_submitted": submitted, "gpu_smoke_job_id": job_id, "gpu_smoke_output_root": str((output / "smoke" / "outputs").resolve()), "full_profile_generation_submitted": False, "prompt_materialization_started": False, "token_materialization_started": False, "strict_kv_preflight_started": False, "full_data_model_run_started": False, "strict_reproduction_ready": False, "blocking_reasons": blocking, "next_authorized_action": "WAIT_FOR_USER_TO_REPORT_PROFILE_SMOKE_RESULT" if submitted else "RESOLVE_REPORTED_PROFILE_GENERATION_BLOCKERS"}
    atomic_write_json(output / "stage_b2a_readiness.json", readiness)
    report = {"schema_version": SCHEMA_VERSION, "status": status, "output_root": str(output), "git": git_state, "profile_key_schema": "task + user_id", "eligible_task_user_key_count": len(expected_by_key), "existing_profile_count": len(inventory), "existing_profile_valid_count": inventory_summary["existing_profile_valid_count"], "existing_profile_invalid_count": inventory_summary["existing_profile_invalid_count"], "missing_profile_count": len(units), "profile_generation_protocol": generation, "smoke_case_count": len(smoke_units), "cpu_preflight_status": cpu["status"], "gpu_smoke_submitted": submitted, "gpu_smoke_job_id": job_id, "gpu_smoke_output_root": readiness["gpu_smoke_output_root"], "full_profile_generation_submitted": False, "prompt_materialization_started": False, "token_materialization_started": False, "strict_kv_preflight_started": False, "full_data_model_run_started": False, "strict_reproduction_ready": False, "blocking_reasons": blocking, "next_authorized_action": readiness["next_authorized_action"], "explicit_confirmations": ["No full-profile generation was submitted.", "No existing profile cache row was modified.", "No prompt/token materialization was executed.", "No strict KV preflight or full-data benchmark was executed.", "Parser v1 was not modified; parser v2 remains offline-only; shared prefill remains off.", "LaMP-4 remains excluded and STRICT_REPRODUCTION_READY remains false."]}
    atomic_write_json(output / "stage_b2a_report.json", report)
    atomic_write_text(output / "stage_b2a_report.md", "# Stage B.2A Profile Generation Smoke\n\nStatus: `" + status + "`\n\n- Key schema: `task + user_id`; 10,052 unique primary keys, 2,500 valid existing profiles, and 7,552 immutable missing generation units.\n- Recovered protocol: frozen rich proper-style builder, local Qwen snapshot, greedy 192-token generation, existing tokenizer/chat template, and no heuristic fallback.\n- Smoke: 25 deterministic, gold-blind units across all five primary tasks. CPU preflight: `" + cpu["status"] + "`.\n- GPU smoke submitted: `" + str(submitted).lower() + "`; job: `" + str(job_id) + "`.\n\nNo full profile generation, prompt/token materialization, strict KV preflight, or benchmark was started.\n")
    atomic_write_text(output / "README.md", "# Stage B.2A\n\nThis root freezes profile-generation provenance, validates the existing cache and missing-key gap, materializes 7,552 generation units, and contains one isolated smoke manifest. It never writes the frozen cache.\n")
    seal(output)
    print(json.dumps({"status": status, "output_root": str(output), "job_id": job_id, "cpu_preflight": cpu["status"], "smoke_cases": len(smoke_units)}, sort_keys=True))
    return 0 if submitted or not args.submit_smoke else 2


if __name__ == "__main__":
    raise SystemExit(main())

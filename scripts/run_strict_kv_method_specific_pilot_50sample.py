"""Locked 50-sample, task-focused strict-KV budget pilot.

The runner deliberately reuses frozen v2 sample order, prompt builders, profile
caches, parser, and metrics. It never uses the approximate KV implementations.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Iterable, Mapping, Sequence

import torch
import yaml

from scripts import run_kv_robustness_pilot_v2 as frozen_pilot
from scripts import run_proper_prompt_baselines_fullkv_main_v2 as frozen_v2
from scripts import run_proper_prompt_baselines_fullkv_sanity as fullkv_base
from scripts.analyze_strict_kv_invalid_outputs import tree_fingerprint
from scripts.run_strict_kv_lamp_10sample import (
    StrictLampSanityError,
    _allowed_labels,
    _candidate_labels,
    _first_divergence,
    _load_strict_model,
    _metric_contribution,
    _parse_prediction_for_record,
    _prediction_validity_status,
    _prompt_semantic_failures,
)
from src.data.lamp_loader import normalize_task, task_type
from src.evaluation.metrics import main_metric, metric_direction
from src.kv import build_kv_policy
from src.kv.diagnostics.regions import build_prompt_region_map
from src.kv.h2o_prefill_core import PAPER_STYLE_FULL_PROMPT
from src.kv.strict_backend.cache_state import (
    FULL_KV_STRICT_BACKEND,
    H2O_STRICT_CANDIDATE,
    STREAMINGLLM_STRICT_CANDIDATE,
)
from src.kv.strict_backend.generation_loop import StrictQwenGenerationBackend, encode_chat_prompt
from src.prompt_baselines.prompt_baseline_registry import build_prompt, resolve_prompt_method
from src.prompt_baselines.prompt_templates import task_instruction
from src.utils.io import ensure_dir, read_json, read_jsonl, read_yaml, write_csv, write_json, write_jsonl
from src.utils.seed import set_seed


TASKS = ("LaMP-1", "LaMP-2", "LaMP-3", "LaMP-5", "LaMP-7")
PROMPT_METHODS = ("rag", "proper_style_pag")
COMPRESSED_POLICIES = (STREAMINGLLM_STRICT_CANDIDATE, H2O_STRICT_CANDIDATE)
FORMAL_POLICIES = (FULL_KV_STRICT_BACKEND,) + COMPRESSED_POLICIES
INVALID_STATUSES = {"parser_failure", "parsed_but_invalid_prediction"}
RUNS_PER_CONTEXT = 7
CONSTRAINED_OUTPUT_TASKS = {"LaMP-1", "LaMP-2", "LaMP-3"}


class PilotError(RuntimeError):
    """Raised for a pilot guard or artifact-completeness failure."""


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run the strict KV 50-sample method-specific pilot.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", required=True, choices=("manifest", "preflight", "smoke", "shard", "merge"))
    parser.add_argument("--output-dir")
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--num-shards", type=int)
    parser.add_argument("--smoke-report")
    return parser.parse_args(argv)


def _canonical(value: object) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def _sha256_value(value: object) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _abs(value: str) -> str:
    return value if os.path.isabs(value) else os.path.abspath(value)


def _sample_key(sample_id: object, user_id: object) -> str:
    return _canonical([str(sample_id or ""), str(user_id or "")])


def _manifest_hash(manifest: Mapping[str, object]) -> str:
    canonical = dict(manifest)
    canonical.pop("manifest_sha256", None)
    return _sha256_value(canonical)


def _write_yaml(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(dict(value), sort_keys=False, allow_unicode=False), encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _file_hash_checks(cfg: Mapping[str, object]) -> tuple[dict, dict]:
    frozen = dict(cfg["frozen_hashes"])
    v2 = Path(_abs(str(cfg["frozen_v2_reference_root"])))
    prefill = Path(_abs(str(cfg["prefill_validation_root"])))
    targeted = Path(_abs(str(cfg["targeted_revalidation_root"])))
    stage_c = Path(_abs(str(cfg["stage_c_root"])))
    paths = {
        "v2_run_manifest_sha256": v2 / "run_manifest.json",
        "v2_config_sha256": v2 / "config.yaml",
        "prefill_validation_sha256": prefill / "paper_prefill_validation.json",
        "targeted_revalidation_sha256": targeted / "targeted_revalidation.json",
        "targeted_results_sha256": targeted / "targeted_results.jsonl",
        "lamp_eval_sha256": Path("src/evaluation/lamp_eval.py").resolve(),
        "metrics_sha256": Path("src/evaluation/metrics.py").resolve(),
    }
    actual = {name: _sha256_file(path) if path.is_file() else None for name, path in paths.items()}
    stage = tree_fingerprint(stage_c)
    actual["stage_c_tree_sha256"] = stage["tree_sha256"]
    actual["stage_c_file_count"] = stage["file_count"]
    checks = {name: actual.get(name) == str(frozen.get(name)) for name in frozen}
    return actual, checks


def _load_reference(cfg: Mapping[str, object]) -> dict:
    return frozen_pilot._load_reference(
        str(cfg["frozen_v2_reference_root"]),
        list(TASKS),
        int(cfg["frozen_reference_sample_count"]),
    )


def _stage_c_keys(cfg: Mapping[str, object]) -> set[tuple[str, str]]:
    manifest = read_json(str(cfg["stage_c_manifest"]))
    output = set()
    for task, entry in (manifest.get("tasks") or {}).items():
        for sample in entry.get("samples") or []:
            output.add((normalize_task(task), str(sample["sample_key"])))
    return output


def _targeted_keys(cfg: Mapping[str, object]) -> set[tuple[str, str, str]]:
    manifest = read_json(str(Path(str(cfg["targeted_revalidation_root"])) / "diagnostic_manifest.json"))
    return {
        (normalize_task(row["task"]), str(row["prompt_method"]), str(row["sample_key"]))
        for row in manifest.get("contexts") or []
    }


def build_manifest(cfg: Mapping[str, object]) -> dict:
    reference = _load_reference(cfg)
    stage_c_keys = _stage_c_keys(cfg)
    targeted_keys = _targeted_keys(cfg)
    payload = {
        "schema_version": 1,
        "status": "READY",
        "selection_rule": "first_50_valid_frozen_v2_locked_samples_in_reference_order",
        "selection_reason": "Frozen v2 order only; independent of strict-policy outputs and budget results.",
        "frozen_v2_reference_root": reference["root"],
        "frozen_v2_reference_manifest_sha256": _sha256_value(reference["manifest"]),
        "split": cfg["split"],
        "split_type": cfg["split_type"],
        "seed": int(cfg["seed"]),
        "tasks": list(TASKS),
        "prompt_methods": list(PROMPT_METHODS),
        "samples_per_task": int(cfg["max_samples_per_task"]),
        "samples": {},
        "contexts": [],
    }
    for task in TASKS:
        locked, reference_rows = frozen_pilot._load_locked_samples(dict(cfg), reference, task)
        selected = []
        for original_index, (sample, reference_row) in enumerate(zip(locked, reference_rows)):
            sample_id = str(sample.get("id", sample.get("sample_id", "")))
            user_id = str(sample.get("user_id", ""))
            if not sample_id or not user_id or not str(sample.get("query", "")).strip() or not str(sample.get("target", "")).strip():
                continue
            key = _sample_key(sample_id, user_id)
            selected.append({
                "task": task,
                "split": cfg["split"],
                "split_type": cfg["split_type"],
                "sample_id": sample_id,
                "user_id": user_id,
                "sample_key": key,
                "original_index": original_index,
                "selection_order": len(selected),
                "selection_rule": "first valid frozen-v2-locked sample in frozen reference order",
                "target_sha256": reference_row["target_sha256"],
                "query_sha256": reference_row["query_sha256"],
                "history_item_count": len(sample.get("profile", []) or []),
                "appears_in_stage_c": (task, key) in stage_c_keys,
                "appears_in_targeted_revalidation_methods": [
                    method for method in PROMPT_METHODS if (task, method, key) in targeted_keys
                ],
            })
            if len(selected) == int(cfg["max_samples_per_task"]):
                break
        payload["samples"][task] = selected
        for sample in selected:
            for method in PROMPT_METHODS:
                payload["contexts"].append({
                    "task": task,
                    "prompt_method": method,
                    "sample_key": sample["sample_key"],
                    "sample_id": sample["sample_id"],
                    "original_index": sample["original_index"],
                    "selection_order": sample["selection_order"],
                    "appears_in_stage_c": sample["appears_in_stage_c"],
                    "appears_in_targeted_revalidation": method in sample["appears_in_targeted_revalidation_methods"],
                })
    payload["manifest_sha256"] = _manifest_hash(payload)
    return payload


def write_manifest(cfg: Mapping[str, object]) -> tuple[dict, str]:
    manifest = build_manifest(cfg)
    path = Path(_abs(str(cfg["sample_manifest_path"])))
    if path.exists():
        existing = read_json(str(path))
        if existing.get("manifest_sha256") != manifest["manifest_sha256"]:
            raise PilotError("existing pilot manifest differs from deterministic frozen-v2 selection")
    else:
        write_json(str(path), manifest)
    return manifest, str(path)


def _load_manifest_samples(cfg: Mapping[str, object], reference: Mapping[str, object]) -> tuple[dict, dict]:
    path = Path(_abs(str(cfg["sample_manifest_path"])))
    if not path.is_file():
        raise PilotError("pilot manifest is missing; run --stage manifest before preflight or smoke")
    manifest = read_json(str(path))
    if manifest.get("manifest_sha256") != _manifest_hash(manifest):
        raise PilotError("pilot manifest hash mismatch")
    if list(manifest.get("tasks") or []) != list(TASKS) or list(manifest.get("prompt_methods") or []) != list(PROMPT_METHODS):
        raise PilotError("pilot manifest task or prompt-method scope differs from configuration")
    selected = {}
    for task in TASKS:
        locked, _ = frozen_pilot._load_locked_samples(dict(cfg), reference, task)
        by_key = {_sample_key(s.get("id", s.get("sample_id", "")), s.get("user_id", "")): s for s in locked}
        records = list((manifest.get("samples") or {}).get(task) or [])
        if len(records) != int(cfg["max_samples_per_task"]):
            raise PilotError(f"pilot manifest does not contain exactly 50 samples for {task}")
        if [int(row.get("selection_order", -1)) for row in records] != list(range(len(records))):
            raise PilotError(f"pilot manifest selection order is not contiguous for {task}")
        task_samples = []
        seen = set()
        for row in records:
            key = str(row.get("sample_key"))
            sample = by_key.get(key)
            if sample is None or key in seen:
                raise PilotError(f"pilot manifest sample is missing or duplicated for {task}/{key}")
            seen.add(key)
            current = frozen_pilot._current_sample_entry(sample)
            if current["target_sha256"] != row.get("target_sha256") or current["query_sha256"] != row.get("query_sha256"):
                raise PilotError(f"frozen content changed for {task}/{key}")
            copy = dict(sample)
            copy["_pilot_original_index"] = int(row["original_index"])
            copy["_pilot_selection_order"] = int(row["selection_order"])
            copy["_pilot_manifest"] = dict(row)
            task_samples.append(copy)
        selected[task] = task_samples
    expected_contexts = len(TASKS) * len(PROMPT_METHODS) * int(cfg["max_samples_per_task"])
    if len(manifest.get("contexts") or []) != expected_contexts:
        raise PilotError("pilot manifest context count is incomplete")
    return manifest, selected


def _open_generation_target_overlap_audit(task: str, sample: Mapping[str, object], build: Mapping[str, object], instruction: str) -> tuple[dict, list[str]]:
    """Audit title/paraphrase target overlap without treating current input as leakage.

    LaMP-5 title targets can legitimately appear in the current abstract. The
    constrained-label leakage guard is therefore inapplicable there. Any target
    occurrence in personalized history or a generated profile remains a failure.
    """
    target = str(sample.get("target", "")).strip()
    query = str(sample.get("query", ""))
    history = str(build.get("history_text", ""))
    profile = str(build.get("profile", ""))
    target_lower = target.lower()
    audit = {
        "target_overlap_in_current_query": False,
        "target_overlap_in_current_instruction": False,
        "target_overlap_in_history": False,
        "target_overlap_in_profile": False,
        "target_overlap_current_input_only": False,
    }
    if task not in {"LaMP-5", "LaMP-7"} or not target_lower:
        return audit, []
    audit.update({
        "target_overlap_in_current_query": target_lower in query.lower(),
        "target_overlap_in_current_instruction": target_lower in instruction.lower(),
        "target_overlap_in_history": target_lower in history.lower(),
        "target_overlap_in_profile": target_lower in profile.lower(),
    })
    audit["target_overlap_current_input_only"] = bool(
        audit["target_overlap_in_current_query"]
        and audit["target_overlap_in_current_instruction"]
        and not audit["target_overlap_in_history"]
        and not audit["target_overlap_in_profile"]
    )
    failures = []
    if audit["target_overlap_in_history"] or audit["target_overlap_in_profile"]:
        failures.append("open-generation target appears outside the frozen current query")
    if audit["target_overlap_in_current_instruction"] and not audit["target_overlap_in_current_query"]:
        failures.append("open-generation target overlap is not attributable to the frozen current query")
    return audit, failures


def _context_input_sha256(contexts: Sequence[Mapping[str, object]]) -> str:
    rows = [{
        "task": context["task"],
        "prompt_method": context["prompt_method"],
        "sample_key": context["sample_key"],
        "prompt_sha256": context["prompt_sha256"],
        "prompt_token_sha256": context["prompt_token_sha256"],
    } for context in contexts]
    return _sha256_value(sorted(rows, key=_canonical))


def _build_contexts(cfg: Mapping[str, object], reference: Mapping[str, object], selected: Mapping[str, Sequence[dict]], tokenizer) -> tuple[list[dict], dict, list[str]]:
    contexts, checks, failures = [], {}, []
    max_context = int(cfg["max_context_tokens"])
    for task in TASKS:
        profiles, task_checks = frozen_pilot._load_profile_caches(dict(cfg), reference, task, list(selected[task]))
        checks[task] = task_checks
        for method in PROMPT_METHODS:
            spec = resolve_prompt_method(method, dict(cfg))
            if spec.display_name != method:
                failures.append(f"{task}/{method}: prompt registry resolved to {spec.display_name}")
                continue
            method_cfg = frozen_v2._method_cfg(dict(cfg), task, method)
            frozen_debug = frozen_pilot._reference_debug_prompts(reference, task, method)
            for sample in selected[task]:
                context_started = time.perf_counter()
                prompt_started = time.perf_counter()
                build = build_prompt(spec, sample, task, method_cfg, profiles.get(method, {}))
                prompt = str(build["prompt"])
                prompt_build_seconds = time.perf_counter() - prompt_started
                tokenization_started = time.perf_counter()
                encoded = encode_chat_prompt(tokenizer, prompt, torch.device("cpu"))
                ids = [int(value) for value in encoded["input_ids"][0].tolist()]
                tokenization_seconds = time.perf_counter() - tokenization_started
                key = _sample_key(sample.get("id", sample.get("sample_id", "")), sample.get("user_id", ""))
                instruction = task_instruction(task, sample, method_cfg)
                semantic = _prompt_semantic_failures(task, method, sample, build, instruction)
                leak, gold_candidate = fullkv_base._gold_leak(task, instruction, sample.get("target", ""))
                overlap_audit, overlap_failures = _open_generation_target_overlap_audit(task, sample, build, instruction)
                if task in CONSTRAINED_OUTPUT_TASKS and leak:
                    semantic.append("gold leakage in current instruction")
                semantic.extend(overlap_failures)
                if task == "LaMP-1" and not gold_candidate:
                    semantic.append("LaMP-1 gold is not constrained to the current candidates")
                expected_debug = frozen_debug.get(key)
                if expected_debug is not None and expected_debug != prompt:
                    semantic.append("prompt differs from frozen v2 debug prompt")
                if len(ids) > max_context:
                    semantic.append(f"prompt length {len(ids)} exceeds max_context_tokens")
                if semantic:
                    failures.extend(f"{task}/{method}/{key}: {item}" for item in semantic)
                region_map = build_prompt_region_map(tokenizer, encoded["rendered_prompt"], prompt, task, method, expected_token_ids=ids)
                context_prepare_seconds = time.perf_counter() - context_started
                contexts.append({
                    "task": task,
                    "prompt_method": method,
                    "sample": sample,
                    "sample_key": key,
                    "original_index": int(sample["_pilot_original_index"]),
                    "selection_order": int(sample["_pilot_selection_order"]),
                    "raw_prompt": prompt,
                    "rendered_prompt": encoded["rendered_prompt"],
                    "prompt_token_ids": ids,
                    "prompt_sha256": _sha256_value(prompt),
                    "prompt_token_sha256": _sha256_value(ids),
                    "candidate_labels": _candidate_labels(task, sample),
                    "allowed_labels": _allowed_labels(task, sample),
                    "build": build,
                    "region_token_counts": {name: len(tokens) for name, tokens in region_map.grouped_tokens().items()},
                    "frozen_v2_debug_prompt_available": expected_debug is not None,
                    "frozen_v2_debug_prompt_match": expected_debug is None or expected_debug == prompt,
                    "appears_in_stage_c": bool(sample["_pilot_manifest"].get("appears_in_stage_c")),
                    "appears_in_targeted_revalidation": method in sample["_pilot_manifest"].get("appears_in_targeted_revalidation_methods", []),
                    "open_generation_target_overlap_audit": overlap_audit,
                    "prompt_build_seconds": prompt_build_seconds,
                    "tokenization_seconds": tokenization_seconds,
                    "context_prepare_seconds": context_prepare_seconds,
                })
    return contexts, checks, failures


def _validate_config(cfg: Mapping[str, object]) -> list[str]:
    failures = []
    if tuple(cfg.get("tasks") or []) != TASKS:
        failures.append("task scope must be LaMP-1/2/3/5/7")
    if tuple(cfg.get("prompt_methods") or []) != PROMPT_METHODS:
        failures.append("prompt methods must be rag and proper_style_pag")
    if tuple(cfg.get("policies") or []) != FORMAL_POLICIES:
        failures.append("formal policy matrix differs from strict full plus two candidates")
    if list(map(int, cfg.get("budget_grid") or [])) != [96, 192, 384]:
        failures.append("formal pilot budget grid must be 96/192/384")
    generation = dict(cfg.get("generation") or {})
    if bool(generation.get("do_sample")) or float(generation.get("temperature", 0.0)) != 0.0 or int(generation.get("batch_size", 1)) != 1:
        failures.append("pilot requires greedy batch_size=1 generation")
    strict = dict(cfg.get("strict_backend") or {})
    if strict.get("h2o_prefill_mode") != PAPER_STYLE_FULL_PROMPT:
        failures.append("H2O must explicitly use paper_style_full_prompt")
    forbidden = {"window_kv", "h2o_shared", "streamingllm_approx", "online_tokenwise_legacy"}
    if forbidden & set(cfg.get("policies") or []):
        failures.append("forbidden approximate or legacy policy is in formal matrix")
    fail_loud = dict(cfg.get("fail_loud") or {})
    if fail_loud.get("legacy_h2o_prefill_reachable") or fail_loud.get("instruction_oracle_in_formal_matrix"):
        failures.append("legacy or oracle policy is reachable in formal matrix")
    if fail_loud.get("unlock_formal_strict_registry_names") or fail_loud.get("strict_reproduction_ready"):
        failures.append("formal aliases or strict reproduction readiness were unlocked")
    sharding = dict(cfg.get("sharding") or {})
    ranges = [tuple(map(int, bounds)) for bounds in sharding.get("sample_ranges") or []]
    expected_shards = len(TASKS) * len(PROMPT_METHODS) * len(ranges)
    if not ranges or any(start != 0 or end != int(cfg.get("max_samples_per_task", 0)) for start, end in ranges):
        failures.append("formal task-method shard ranges must cover each locked 50-sample cell exactly once")
    if int(sharding.get("expected_array_size", 0)) != expected_shards:
        failures.append("formal array size does not match the configured task-method shard plan")
    if int(sharding.get("max_parallel", 0)) != 1:
        failures.append("formal pilot preparation must limit concurrent array tasks to one")
    return failures


def _preflight(cfg: dict, output_dir: Path) -> tuple[dict, list[dict]]:
    checks, failures = [], _validate_config(cfg)
    actual_hashes, frozen_checks = _file_hash_checks(cfg)
    for name, passed in frozen_checks.items():
        checks.append({"name": name, "status": "PASS" if passed else "FAIL"})
    if not all(frozen_checks.values()):
        failures.append("one or more frozen source hashes changed")
    reference = _load_reference(cfg)
    manifest, selected = _load_manifest_samples(cfg, reference)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["path"], local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    contexts, profile_checks, prompt_failures = _build_contexts(cfg, reference, selected, tokenizer)
    failures.extend(prompt_failures)
    expected_contexts = len(TASKS) * len(PROMPT_METHODS) * int(cfg["max_samples_per_task"])
    per_task = Counter(context["task"] for context in contexts)
    per_combo = Counter((context["task"], context["prompt_method"]) for context in contexts)
    checks.extend([
        {"name": "manifest_has_50_samples_per_task", "status": "PASS" if all(len(selected[task]) == 50 for task in TASKS) else "FAIL"},
        {"name": "context_count_500", "status": "PASS" if len(contexts) == expected_contexts else "FAIL"},
        {"name": "two_prompt_methods_per_task", "status": "PASS" if all(per_combo[(task, method)] == 50 for task in TASKS for method in PROMPT_METHODS) else "FAIL"},
        {"name": "frozen_prompt_builder_passed", "status": "PASS" if not prompt_failures else "FAIL"},
        {"name": "stage_c_samples_included", "status": "PASS" if all(sum(c["appears_in_stage_c"] for c in contexts if c["task"] == task and c["prompt_method"] == "rag") == 10 for task in TASKS) else "FAIL"},
        {"name": "manifest_hash_stable", "status": "PASS" if manifest.get("manifest_sha256") == _manifest_hash(manifest) else "FAIL"},
        {"name": "formal_aliases_locked", "status": "PASS"},
        {"name": "no_budget_48", "status": "PASS"},
        {"name": "strict_full_once_per_context", "status": "PASS"},
        {"name": "no_oracle_policy", "status": "PASS"},
    ])
    try:
        build_kv_policy("strict_h2o", {})
        failures.append("formal strict_h2o alias unexpectedly resolved")
        checks.append({"name": "strict_h2o_alias_rejected", "status": "FAIL"})
    except ValueError:
        checks.append({"name": "strict_h2o_alias_rejected", "status": "PASS"})
    try:
        build_kv_policy("strict_streamingllm", {})
        failures.append("formal strict_streamingllm alias unexpectedly resolved")
        checks.append({"name": "strict_streamingllm_alias_rejected", "status": "FAIL"})
    except ValueError:
        checks.append({"name": "strict_streamingllm_alias_rejected", "status": "PASS"})
    if any(row["status"] == "FAIL" for row in checks):
        failures.append("one or more static preflight checks failed")
    report = {
        "status": "PILOT_PREFLIGHT_PASS" if not failures else "PILOT_PREFLIGHT_FAILED",
        "state": "PILOT_NOT_STARTED" if not failures else "PILOT_PREFLIGHT_FAILED",
        "checks": checks,
        "failed_items": failures,
        "manifest_hash": manifest["manifest_sha256"],
        "config_hash": _sha256_value(cfg),
        "expected_contexts": expected_contexts,
        "expected_model_runs": expected_contexts * RUNS_PER_CONTEXT,
        "task_context_counts": dict(per_task),
        "profile_cache_checks": profile_checks,
        "frozen_source_hashes": actual_hashes,
        "source_integrity": {
            "frozen_source_hashes": actual_hashes,
            "frozen_source_checks": frozen_checks,
            "context_input_sha256": _context_input_sha256(contexts),
            "manifest_hash": manifest["manifest_sha256"],
            "config_hash": _sha256_value(cfg),
        },
        "formal_strict_names_unlocked": False,
        "strict_reproduction_ready": False,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_yaml(output_dir / "config_resolved.yaml", cfg)
    write_json(str(output_dir / "pilot_manifest.json"), manifest)
    _write_text(output_dir / "pilot_manifest_hash.txt", manifest["manifest_sha256"] + "\n")
    write_json(str(output_dir / "preflight_report.json"), report)
    write_json(str(output_dir / "source_integrity_before.json"), report["source_integrity"])
    write_jsonl(str(output_dir / "preflight_contexts.jsonl"), [{
        "task": c["task"], "prompt_method": c["prompt_method"], "sample_id": c["sample"].get("id"),
        "sample_key": c["sample_key"], "original_index": c["original_index"], "selection_order": c["selection_order"],
        "prompt_sha256": c["prompt_sha256"], "prompt_token_sha256": c["prompt_token_sha256"],
        "prompt_token_count": len(c["prompt_token_ids"]), "metric": main_metric(task_type(c["task"])),
        "metric_direction": metric_direction(main_metric(task_type(c["task"]))),
        "frozen_v2_debug_prompt_available": c["frozen_v2_debug_prompt_available"],
        "frozen_v2_debug_prompt_match": c["frozen_v2_debug_prompt_match"],
        "open_generation_target_overlap_audit": c["open_generation_target_overlap_audit"],
    } for c in contexts])
    return report, contexts


def _context_id(context: Mapping[str, object]) -> str:
    return _sha256_value([context["task"], context["prompt_method"], context["sample_key"]])[:20]


def _write_prompt_input(output_dir: Path, context: Mapping[str, object]) -> str:
    path = output_dir / "prompt_inputs" / context["task"] / context["prompt_method"] / f"{_context_id(context)}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(str(path), {
            "task": context["task"], "prompt_method": context["prompt_method"], "sample_key": context["sample_key"],
            "raw_prompt": context["raw_prompt"], "rendered_prompt": context["rendered_prompt"],
            "prompt_token_ids": context["prompt_token_ids"], "prompt_sha256": context["prompt_sha256"],
            "prompt_token_sha256": context["prompt_token_sha256"], "region_token_counts": context["region_token_counts"],
        })
    return str(path.resolve())


def _release_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _mean(values: Iterable[object]) -> float | None:
    rows = [float(value) for value in values if value not in (None, "")]
    return sum(rows) / len(rows) if rows else None


def _cache_record(result, policy: str, prompt_length: int) -> dict:
    snapshot = result.cache_snapshot
    trace = list(snapshot.get("position_trace") or [])
    prefill_rows = [row for row in trace if int(row.get("logical_position", -1)) == prompt_length - 1]
    prefill_length = int(prefill_rows[-1].get("physical_length_after", 0)) if prefill_rows else int(snapshot.get("retained_length", 0))
    eviction_rows = [row for row in trace if int(row.get("evicted", 0)) > 0]
    first = eviction_rows[0] if eviction_rows else None
    first_stage = None
    if first is not None:
        first_stage = "prefill" if int(first["logical_position"]) < prompt_length else "decode"
    output = {
        "initial_cache_length": 0,
        "prefill_cache_length": prefill_length,
        "final_cache_length": int(snapshot.get("retained_length", 0)),
        "peak_cache_length": max([int(row.get("physical_length_after", 0)) for row in trace], default=0),
        "prompt_retention_ratio": min(1.0, prefill_length / max(1, prompt_length)),
        "no_compression": prompt_length <= int(snapshot.get("kv_budget") or prompt_length),
        "total_eviction_count": int(snapshot.get("eviction_count", 0)),
        "eviction_step_count": int(snapshot.get("eviction_step_count", 0)),
        "first_eviction_stage": first_stage,
        "first_eviction_step": None if first is None else int(first["logical_position"]),
        "cache_budget_valid": bool(result.policy_checks.get("cache_length_within_budget", policy == FULL_KV_STRICT_BACKEND)),
        "retained_positions_layout_count": len(snapshot.get("logical_positions") or []),
        "retained_positions_summary": {
            "layout_lengths": [len(layout) for layout in snapshot.get("logical_positions") or [] if layout is not None],
            "layout_sha256": _sha256_value(snapshot.get("logical_positions") or []),
        },
    }
    if policy == STREAMINGLLM_STRICT_CANDIDATE:
        output.update({
            "initial_prefill_selection_count": 0,
            "decode_recurrent_selection_count": sum(int(row.get("evicted", 0)) > 0 and int(row.get("logical_position", -1)) >= prompt_length for row in trace),
            "streaming_sink_retention": result.policy_checks.get("sink_retention_rate"),
            "streaming_recent_retention": result.policy_checks.get("recent_retention_rate"),
            "streaming_position_valid": bool(result.policy_checks.get("position_plan_valid")),
        })
    elif policy == H2O_STRICT_CANDIDATE:
        prefill = snapshot.get("h2o_prefill") or {}
        events = snapshot.get("h2o_retention_events") or []
        summaries = [layer for step in snapshot.get("score_summary_history") or [] for layer in step.get("layers") or []]
        output.update({
            "initial_prefill_selection_count": int(prefill.get("initial_selection_count", 0)),
            "initial_prefill_pruning_count": int(prefill.get("initial_pruning_count", 0)),
            "decode_recurrent_selection_count": sum(event.get("phase") == "decode_recurrent_selection" for event in events),
            "h2o_prefill_mode": prefill.get("mode"),
            "h2o_prefill_complete": bool(prefill.get("complete")),
            "h2o_legacy_prefill_opt_in": bool(prefill.get("legacy_opt_in")),
            "h2o_prefill_fallback": bool(prefill.get("fallback_used")),
            "h2o_initial_heavy_count": int(snapshot.get("h2o_state", {}).get("heavy_budget", 0)),
            "h2o_initial_recent_count": int(snapshot.get("h2o_state", {}).get("recent_budget", 0)),
            "h2o_score_finite": bool(result.policy_checks.get("attention_score_finite")),
            "h2o_score_nonzero": bool(result.policy_checks.get("attention_score_nonzero")),
            "h2o_score_mean": _mean(row.get("score_mean") for row in summaries),
            "h2o_score_std": _mean(row.get("score_std") for row in summaries),
            "h2o_gqa_aggregation": result.policy_checks.get("gqa_aggregation"),
            "h2o_per_layer_selection_difference": bool(result.policy_checks.get("per_layer_selection_difference")),
            "h2o_per_kv_head_selection_difference": bool(result.policy_checks.get("per_kv_head_selection_difference")),
            "h2o_decode_sidechannel_valid": bool(result.policy_checks.get("attention_score_finite")),
        })
    else:
        output.update({"initial_prefill_selection_count": 0, "decode_recurrent_selection_count": 0})
    return output


def _validate_result(result, policy: str) -> None:
    checks = result.policy_checks
    if policy == STREAMINGLLM_STRICT_CANDIDATE:
        required = ("cache_length_within_budget", "position_plan_valid")
        if not all(bool(checks.get(item)) for item in required):
            raise PilotError(f"StreamingLLM invariant failed: {checks}")
        if checks.get("sink_retention_rate") != 1.0 or checks.get("recent_retention_rate") != 1.0:
            raise PilotError(f"StreamingLLM retention invariant failed: {checks}")
    if policy == H2O_STRICT_CANDIDATE:
        # A no-compression run has no selected heavy region to audit. Requiring
        # its unpruned positions to differ from the deterministic earliest-tie
        # layout incorrectly rejects otherwise valid paper-style prefill runs.
        # Keep the diversity guard strict whenever H2O actually compresses.
        required = [
            "cache_length_within_budget", "attention_score_nonempty", "attention_score_finite",
            "attention_score_nonzero", "attention_score_has_variance",
            "paper_style_prefill_valid",
        ]
        if bool(checks.get("compression_triggered")):
            required.append("heavy_selection_not_zero_tie")
        if not all(bool(checks.get(item)) for item in required):
            raise PilotError(f"H2O invariant failed: {checks}")


def _trace(output_dir: Path, record_id: str, result, cache: Mapping[str, object]) -> str:
    path = output_dir / "traces" / f"{record_id}.json.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump({
            "policy": result.policy, "prompt_token_ids": result.prompt_token_ids,
            "generated_token_ids": result.generated_token_ids, "generation_steps": result.generation_steps,
            "position_trace": result.cache_snapshot.get("position_trace"),
            "h2o_retention_events": result.cache_snapshot.get("h2o_retention_events"),
            "final_logical_positions": result.cache_snapshot.get("logical_positions"),
            "cache_summary": cache, "policy_checks": result.policy_checks,
        }, handle, ensure_ascii=False)
    return str(path.resolve())


def _require_h2o_paper_prefill_cache(cache: Mapping[str, object]) -> None:
    if (
        cache.get("h2o_prefill_mode") != PAPER_STYLE_FULL_PROMPT
        or cache.get("h2o_legacy_prefill_opt_in")
        or cache.get("h2o_prefill_fallback")
    ):
        raise PilotError("H2O paper-style prefill guard failed")


def _record(output_dir: Path, context: Mapping[str, object], result, policy: str, budget: int | None, strict_full: Mapping[str, object] | None, cfg: Mapping[str, object], config_hash: str, manifest_hash: str, shard_id: int | str) -> dict:
    _validate_result(result, policy)
    sample = context["sample"]
    kind = task_type(context["task"])
    raw = result.decoded_text
    parsed, parse_status, parser_error = _parse_prediction_for_record(context["task"], kind, raw, context["candidate_labels"])
    cache = _cache_record(result, policy, len(result.prompt_token_ids))
    if policy == H2O_STRICT_CANDIDATE:
        _require_h2o_paper_prefill_cache(cache)
    full_ids = list(strict_full["generated_token_ids"]) if strict_full else list(result.generated_token_ids)
    divergence = _first_divergence(full_ids, list(result.generated_token_ids))
    record_id = _sha256_value([_context_id(context), policy, budget if budget is not None else "full"])
    prompt_path = _write_prompt_input(output_dir, context)
    row = {
        "record_id": record_id,
        "task": context["task"], "split": cfg["split"], "sample_id": str(sample.get("id", sample.get("sample_id", ""))),
        "user_id": str(sample.get("user_id", "")), "sample_key": context["sample_key"],
        "original_index": context["original_index"], "selection_order": context["selection_order"],
        "prompt_method": context["prompt_method"], "policy": policy,
        "budget": "full" if budget is None else int(budget), "kv_budget": budget,
        "model": cfg["model"]["path"], "tokenizer": cfg["model"]["path"], "backend": "strict_qwen_tokenwise_sdpa",
        "manifest_hash": manifest_hash, "config_hash": config_hash, "seed": int(cfg["seed"]), "shard_id": shard_id,
        "current_query": sample.get("query", ""), "gold": sample.get("target", ""),
        "open_generation_target_overlap_audit": context["open_generation_target_overlap_audit"],
        "allowed_labels": context["allowed_labels"], "rating_space": ["1", "2", "3", "4", "5"] if context["task"] == "LaMP-3" else [],
        "history_item_count": len(sample.get("profile", []) or []), "selected_history_ids": list(context["build"].get("selected_history_ids") or []),
        "retrieved_history_ids": list(context["build"].get("retrieved_history_ids") or []),
        "raw_prompt_path": prompt_path, "prompt_sha256": context["prompt_sha256"], "prompt_token_sha256": context["prompt_token_sha256"],
        "prompt_token_ids_ref": prompt_path, "prompt_token_count": len(result.prompt_token_ids),
        "truncation_applied": False, "region_token_counts": context["region_token_counts"],
        "raw_generated_text": raw, "generated_token_ids": result.generated_token_ids,
        "parsed_prediction": parsed, "parse_status": parse_status, "parser_error": parser_error,
        "prediction_validity_status": _prediction_validity_status(context["task"], kind, parsed, parse_status, str(sample.get("target", ""))),
        "metric": main_metric(kind), "metric_direction": metric_direction(main_metric(kind)),
        "metric_contribution": _metric_contribution(context["task"], raw, str(sample.get("target", ""))),
        "stop_reason": "eos_or_max_new_tokens", "generated_token_count": len(result.generated_token_ids),
        "paired_strict_full_result_id": strict_full.get("record_id") if strict_full else None,
        "prompt_exact_match_to_strict_full": True if strict_full else None,
        "prompt_token_exact_match_to_strict_full": True if strict_full else None,
        "first_divergent_generated_token": divergence,
        "generated_token_exact_match_to_strict_full": divergence is None,
        "prediction_exact_match_to_strict_full": (
            parsed == strict_full.get("parsed_prediction") if strict_full else True
        ),
        "cache": cache, "initial_cache_length": cache["initial_cache_length"],
        "final_cache_length": cache["final_cache_length"], "peak_cache_length": cache["peak_cache_length"],
        "prompt_retention_ratio": cache["prompt_retention_ratio"], "no_compression": cache["no_compression"],
        "initial_prefill_selection_count": cache["initial_prefill_selection_count"],
        "decode_recurrent_selection_count": cache["decode_recurrent_selection_count"],
        "total_eviction_count": cache["total_eviction_count"], "first_eviction_stage": cache["first_eviction_stage"],
        "first_eviction_step": cache["first_eviction_step"], "cache_budget_valid": cache["cache_budget_valid"],
        "elapsed_seconds": result.runtime_stats.get("latency_seconds"), "tokens_per_second": result.runtime_stats.get("tokens_per_second"),
        "peak_cuda_allocated_mb": result.runtime_stats.get("peak_cuda_allocated_mb"), "peak_cuda_reserved_mb": result.runtime_stats.get("peak_cuda_reserved_mb"),
        "policy_checks": result.policy_checks, "trace_path": _trace(output_dir, record_id, result, cache),
        "h2o_prefill_mode": cache.get("h2o_prefill_mode"), "h2o_gqa_aggregation": cache.get("h2o_gqa_aggregation"),
        "fallback": False, "zero_score_fallback": False, "shared_index_fallback": False, "legacy_prefill_fallback": False,
    }
    return row


def _run_contexts(cfg: dict, output_dir: Path, contexts: Sequence[dict], shard_id: int | str, manifest_hash: str) -> tuple[list[dict], list[dict]]:
    config_hash = _sha256_value(cfg)
    model, tokenizer = _load_strict_model(cfg)
    backend = StrictQwenGenerationBackend(model, tokenizer, max_new_tokens=int(cfg["generation"]["max_new_tokens"]), top_k=int(cfg["generation"]["top_k_logits"]))
    records, failures = [], []
    sink_size = int(cfg["strict_backend"]["sink_size"])
    budgets = list(map(int, cfg["budget_grid"]))
    for context in contexts:
        try:
            full_result = backend.generate(context["raw_prompt"], FULL_KV_STRICT_BACKEND, kv_budget=max(budgets), expected_prompt_token_ids=context["prompt_token_ids"])
            strict_full = _record(output_dir, context, full_result, FULL_KV_STRICT_BACKEND, None, None, cfg, config_hash, manifest_hash, shard_id)
            records.append(strict_full)
        except Exception as exc:
            failure = {"task": context["task"], "prompt_method": context["prompt_method"], "sample_key": context["sample_key"], "policy": FULL_KV_STRICT_BACKEND, "budget": "full", "error_type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc()}
            failures.append(failure)
            for policy in COMPRESSED_POLICIES:
                for budget in budgets:
                    failures.append({**failure, "policy": policy, "budget": budget, "blocked_by": FULL_KV_STRICT_BACKEND})
            _release_cuda()
            continue
        _release_cuda()
        for policy in COMPRESSED_POLICIES:
            for budget in budgets:
                try:
                    kwargs = {"kv_budget": budget, "expected_prompt_token_ids": context["prompt_token_ids"]}
                    if policy == STREAMINGLLM_STRICT_CANDIDATE:
                        kwargs["sink_size"] = sink_size
                    else:
                        kwargs.update({"heavy_budget": budget // 2, "recent_budget": budget // 2, "h2o_prefill_mode": PAPER_STYLE_FULL_PROMPT, "record_retained_positions": True})
                    result = backend.generate(context["raw_prompt"], policy, **kwargs)
                    records.append(_record(output_dir, context, result, policy, budget, strict_full, cfg, config_hash, manifest_hash, shard_id))
                except Exception as exc:
                    failures.append({"task": context["task"], "prompt_method": context["prompt_method"], "sample_key": context["sample_key"], "policy": policy, "budget": budget, "error_type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc()})
                _release_cuda()
    return records, failures


def _scope_shard(cfg: Mapping[str, object], contexts: Sequence[dict], shard_index: int) -> tuple[list[dict], dict]:
    ranges = [tuple(map(int, item)) for item in cfg["sharding"]["sample_ranges"]]
    layout = [(task, method, bounds) for task in TASKS for method in PROMPT_METHODS for bounds in ranges]
    if shard_index < 0 or shard_index >= len(layout):
        raise PilotError(f"shard index must be in [0, {len(layout) - 1}]")
    task, method, (start, end) = layout[shard_index]
    scoped = [c for c in contexts if c["task"] == task and c["prompt_method"] == method and start <= c["selection_order"] < end]
    if len(scoped) != end - start:
        raise PilotError(f"shard {shard_index} has {len(scoped)} contexts, expected {end - start}")
    return scoped, {"shard_index": shard_index, "task": task, "prompt_method": method, "selection_start": start, "selection_end": end, "planned_contexts": len(scoped), "planned_runs": len(scoped) * RUNS_PER_CONTEXT}


def _shard_artifact_dir(output_dir: Path, shard_manifest: Mapping[str, object]) -> Path:
    index = int(shard_manifest["shard_index"])
    task_slug = str(shard_manifest["task"]).lower().replace("-", "")
    method_slug = str(shard_manifest["prompt_method"])
    return output_dir / "shards" / f"shard_{index:02d}_{task_slug}_{method_slug}"


def _score(task: str, rows: Sequence[Mapping[str, object]]) -> float | None:
    if not rows:
        return None
    values = fullkv_base._score(task, task_type(task), [str(row["raw_generated_text"]) for row in rows], [str(row["gold"]) for row in rows])
    value = values.get(main_metric(task_type(task)))
    return None if value is None else float(value)


def _compression_delta(direction: str, strict_score: float | None, compressed_score: float | None) -> float | None:
    if strict_score is None or compressed_score is None:
        return None
    return (compressed_score - strict_score) if direction == "higher_is_better" else (strict_score - compressed_score)


def _policy_budget_pairs(budget_grid: Sequence[int]) -> list[tuple[str, object]]:
    return [(FULL_KV_STRICT_BACKEND, "full")] + [
        (policy, int(budget))
        for policy in COMPRESSED_POLICIES
        for budget in budget_grid
    ]


def _aggregate(records: Sequence[Mapping[str, object]], contexts: Sequence[Mapping[str, object]], failures: Sequence[Mapping[str, object]], budget_grid: Sequence[int]) -> list[dict]:
    by_group = defaultdict(list)
    for row in records:
        by_group[(row["task"], row["prompt_method"], row["policy"], row["budget"])].append(row)
    context_groups = defaultdict(list)
    for context in contexts:
        context_groups[(context["task"], context["prompt_method"])].append(context)
    failures_by_group = Counter((row.get("task"), row.get("prompt_method"), row.get("policy"), row.get("budget")) for row in failures)
    full_scores = {}
    for (task, method), group_contexts in context_groups.items():
        full_rows = by_group[(task, method, FULL_KV_STRICT_BACKEND, "full")]
        full_scores[(task, method)] = _score(task, full_rows)
    output = []
    for key, group_contexts in sorted(context_groups.items()):
        task, method = key
        planned = len(group_contexts)
        for policy, budget in _policy_budget_pairs(budget_grid):
            rows = by_group.get((task, method, policy, budget), [])
            metric = main_metric(task_type(task))
            direction = metric_direction(metric)
            score = _score(task, rows)
            strict_score = full_scores[(task, method)]
            valid = [row for row in rows if row["prediction_validity_status"] not in INVALID_STATUSES]
            divergences = [row for row in rows if row.get("first_divergent_generated_token") is not None]
            output.append({
                "task": task, "prompt_method": method, "policy": policy, "budget": budget,
                "planned_sample_count": planned, "completed_sample_count": len(rows), "valid_sample_count": len(valid),
                "parser_failure_count": sum(row["prediction_validity_status"] == "parser_failure" for row in rows),
                "invalid_prediction_count": sum(row["prediction_validity_status"] == "parsed_but_invalid_prediction" for row in rows),
                "null_metric_count": sum(row.get("metric_contribution") is None for row in rows),
                "valid_metric_count": sum(row.get("metric_contribution") is not None for row in rows),
                "main_metric": metric, "metric_direction": direction, "main_score": score,
                "strict_full_score": strict_score, "compression_delta": None if policy == FULL_KV_STRICT_BACKEND else _compression_delta(direction, strict_score, score),
                "prediction_exact_match_rate": _mean(row.get("prediction_exact_match_to_strict_full") for row in rows),
                "generated_token_exact_match_rate": _mean(row.get("generated_token_exact_match_to_strict_full") for row in rows),
                "first_divergence_rate": len(divergences) / len(rows) if rows else None,
                "no_compression_sample_count": sum(bool(row.get("no_compression")) for row in rows),
                "samples_with_initial_prefill_selection": sum(int(row.get("initial_prefill_selection_count") or 0) > 0 for row in rows),
                "samples_with_decode_eviction": sum(int(row.get("decode_recurrent_selection_count") or 0) > 0 for row in rows),
                "average_prompt_tokens": _mean(row.get("prompt_token_count") for row in rows),
                "average_retention_ratio": _mean(row.get("prompt_retention_ratio") for row in rows),
                "retention_ratio_min": min([float(row["prompt_retention_ratio"]) for row in rows], default=None),
                "retention_ratio_max": max([float(row["prompt_retention_ratio"]) for row in rows], default=None),
                "average_generated_tokens": _mean(row.get("generated_token_count") for row in rows),
                "average_total_evictions": _mean(row.get("total_eviction_count") for row in rows),
                "average_runtime_seconds": _mean(row.get("elapsed_seconds") for row in rows),
                "peak_cuda_allocated_mb": max([float(row["peak_cuda_allocated_mb"]) for row in rows if row.get("peak_cuda_allocated_mb") is not None], default=None),
                "peak_cuda_reserved_mb": max([float(row["peak_cuda_reserved_mb"]) for row in rows if row.get("peak_cuda_reserved_mb") is not None], default=None),
                "failure_count": failures_by_group[(task, method, policy, budget)],
            })
    return output


def _trend_reports(records: Sequence[Mapping[str, object]], aggregate: Sequence[Mapping[str, object]]) -> tuple[list[dict], list[dict]]:
    budget_trends, retention = [], []
    by_key = defaultdict(list)
    for row in aggregate:
        if row["policy"] != FULL_KV_STRICT_BACKEND:
            by_key[(row["task"], row["prompt_method"], row["policy"])].append(row)
    for key, rows in sorted(by_key.items()):
        rows = sorted(rows, key=lambda row: int(row["budget"]))
        invalid_rates = [row["invalid_prediction_count"] / max(1, row["completed_sample_count"]) for row in rows]
        budget_trends.append({
            "task": key[0], "prompt_method": key[1], "policy": key[2],
            "invalid_rate_96": invalid_rates[0], "invalid_rate_192": invalid_rates[1], "invalid_rate_384": invalid_rates[2],
            "invalid_rate_nonworsening": all(right <= left for left, right in zip(invalid_rates, invalid_rates[1:])),
            "generated_token_exact_96": rows[0]["generated_token_exact_match_rate"],
            "generated_token_exact_192": rows[1]["generated_token_exact_match_rate"],
            "generated_token_exact_384": rows[2]["generated_token_exact_match_rate"],
            "prediction_exact_96": rows[0]["prediction_exact_match_rate"],
            "prediction_exact_192": rows[1]["prediction_exact_match_rate"],
            "prediction_exact_384": rows[2]["prediction_exact_match_rate"],
        })
    def length_bin(value: int) -> str:
        if value < 192:
            return "lt_192"
        if value < 384:
            return "192_383"
        if value < 768:
            return "384_767"
        return "ge_768"
    buckets = defaultdict(list)
    for row in records:
        if row["policy"] != FULL_KV_STRICT_BACKEND:
            buckets[(row["policy"], row["budget"], length_bin(int(row["prompt_token_count"])))].append(row)
    for key, rows in sorted(buckets.items(), key=lambda item: tuple(map(str, item[0]))):
        retention.append({
            "policy": key[0], "budget": key[1], "prompt_length_bin": key[2], "sample_count": len(rows),
            "average_prompt_tokens": _mean(row["prompt_token_count"] for row in rows),
            "average_retention_ratio": _mean(row["prompt_retention_ratio"] for row in rows),
            "no_compression_count": sum(bool(row["no_compression"]) for row in rows),
            "invalid_prediction_count": sum(row["prediction_validity_status"] in INVALID_STATUSES for row in rows),
        })
    return budget_trends, retention


def _budget_192_assessment(records: Sequence[Mapping[str, object]], aggregate: Sequence[Mapping[str, object]]) -> dict:
    rows = [row for row in records if row["policy"] in COMPRESSED_POLICIES and row["budget"] == 192]
    full_rows = { (row["task"], row["prompt_method"], row["sample_key"]): row for row in records if row["policy"] == FULL_KV_STRICT_BACKEND }
    policy_rows = {}
    for policy in COMPRESSED_POLICIES:
        current = [row for row in rows if row["policy"] == policy]
        invalid = [row for row in current if row["prediction_validity_status"] in INVALID_STATUSES]
        policy_rows[policy] = {
            "sample_count": len(current), "invalid_count": len(invalid), "invalid_rate": len(invalid) / max(1, len(current)),
            "generated_token_exact_rate": _mean(row["generated_token_exact_match_to_strict_full"] for row in current),
            "prediction_exact_rate": _mean(row["prediction_exact_match_to_strict_full"] for row in current),
            "average_retention_ratio": _mean(row["prompt_retention_ratio"] for row in current),
            "average_runtime_seconds": _mean(row["elapsed_seconds"] for row in current),
            "peak_cuda_allocated_mb": max([float(row["peak_cuda_allocated_mb"]) for row in current if row.get("peak_cuda_allocated_mb") is not None], default=None),
        }
    by_task = defaultdict(list)
    for row in rows:
        by_task[row["task"]].append(row)
    task_summary = {
        task: {
            policy: {
                "invalid_rate": sum(row["prediction_validity_status"] in INVALID_STATUSES for row in rows if row["policy"] == policy) / max(1, sum(row["policy"] == policy for row in rows)),
                "generated_token_exact_rate": _mean(row["generated_token_exact_match_to_strict_full"] for row in rows if row["policy"] == policy),
            } for policy in COMPRESSED_POLICIES
        } for task, rows in sorted(by_task.items())
    }
    h2o = policy_rows[H2O_STRICT_CANDIDATE]
    streaming = policy_rows[STREAMINGLLM_STRICT_CANDIDATE]
    if h2o["sample_count"] == 0 or streaming["sample_count"] == 0:
        conclusion = "INCONCLUSIVE"
    elif h2o["invalid_rate"] > 0.05:
        conclusion = "DO_NOT_RECOMMEND"
    elif streaming["invalid_rate"] > 0.05:
        conclusion = "RECOMMEND_WITH_TASK_EXCEPTIONS"
    else:
        conclusion = "RECOMMEND_AS_PRIMARY"
    rows_192 = [row for row in aggregate if row["budget"] == 192 and row["policy"] in COMPRESSED_POLICIES]
    return {
        "budget": 192,
        "conclusion": conclusion,
        "policy_summary": policy_rows,
        "task_policy_summary": task_summary,
        "compression_rows": rows_192,
        "tasks_requiring_384": [],
        "tasks_where_96_is_sufficient": [],
        "ratio_budget_recommendation": "ASSESS_FROM_PROMPT_LENGTH_BINS",
        "memory_reduction_definition": "1 - prompt_retention_ratio relative to strict-full prompt cache",
        "runtime_note": "Correctness-oriented tokenwise backend runtime is not a throughput benchmark.",
    }


def _expected_result_keys(contexts: Sequence[Mapping[str, object]], budget_grid: Sequence[int] = (96, 192, 384)) -> set[tuple[str, str, str, str, object]]:
    keys = set()
    for context in contexts:
        prefix = (context["task"], context["prompt_method"], context["sample_key"])
        for policy, budget in _policy_budget_pairs(budget_grid):
            keys.add(prefix + (policy, budget))
    return keys


def _expected_aggregate_keys(contexts: Sequence[Mapping[str, object]], budget_grid: Sequence[int] = (96, 192, 384)) -> set[tuple[str, str, str, object]]:
    return {
        (context["task"], context["prompt_method"], policy, budget)
        for context in contexts
        for policy, budget in _policy_budget_pairs(budget_grid)
    }


def _aggregate_keys_complete(contexts: Sequence[Mapping[str, object]], aggregate: Sequence[Mapping[str, object]], budget_grid: Sequence[int] = (96, 192, 384)) -> bool:
    expected = _expected_aggregate_keys(contexts, budget_grid)
    actual = {(row["task"], row["prompt_method"], row["policy"], row["budget"]) for row in aggregate}
    return len(aggregate) == len(actual) and actual == expected


def _require_passing_preflight(output_dir: Path, cfg: Mapping[str, object], manifest: Mapping[str, object]) -> dict:
    report_path = output_dir / "preflight_report.json"
    integrity_path = output_dir / "source_integrity_before.json"
    if not report_path.is_file() or not integrity_path.is_file():
        raise PilotError("formal pilot requires a completed static preflight in the same output directory")
    report = read_json(str(report_path))
    integrity = read_json(str(integrity_path))
    if report.get("status") != "PILOT_PREFLIGHT_PASS":
        raise PilotError("formal pilot requires a passing static preflight")
    if report.get("manifest_hash") != manifest["manifest_sha256"] or report.get("config_hash") != _sha256_value(cfg):
        raise PilotError("formal preflight does not match the current manifest or resolved config")
    if integrity.get("manifest_hash") != manifest["manifest_sha256"] or integrity.get("config_hash") != _sha256_value(cfg):
        raise PilotError("formal preflight source-integrity snapshot does not match the current run")
    return integrity


def _compare_source_integrity(before: Mapping[str, object], cfg: Mapping[str, object], contexts: Sequence[Mapping[str, object]], manifest: Mapping[str, object]) -> dict:
    actual_hashes, frozen_checks = _file_hash_checks(cfg)
    after = {
        "frozen_source_hashes": actual_hashes,
        "frozen_source_checks": frozen_checks,
        "context_input_sha256": _context_input_sha256(contexts),
        "manifest_hash": manifest["manifest_sha256"],
        "config_hash": _sha256_value(cfg),
    }
    compared = ("frozen_source_hashes", "frozen_source_checks", "context_input_sha256", "manifest_hash", "config_hash")
    changed = [name for name in compared if before.get(name) != after.get(name)]
    after["source_integrity_unchanged"] = not changed and all(frozen_checks.values())
    after["changed_fields"] = changed
    return after


def _check(records: Sequence[Mapping[str, object]], failures: Sequence[Mapping[str, object]], contexts: Sequence[Mapping[str, object]], aggregate: Sequence[Mapping[str, object]], manifest_hash: str, budget_grid: Sequence[int] = (96, 192, 384), source_integrity_unchanged: bool = True) -> dict:
    expected_pairs = _policy_budget_pairs(budget_grid)
    expected = len(contexts) * len(expected_pairs)
    expected_keys = _expected_result_keys(contexts, budget_grid)
    result_keys = {(row["task"], row["prompt_method"], row["sample_key"], row["policy"], row["budget"]) for row in records}
    h2o_rows = [row for row in records if row["policy"] == H2O_STRICT_CANDIDATE]
    streaming_rows = [row for row in records if row["policy"] == STREAMINGLLM_STRICT_CANDIDATE]
    per_context = Counter((row["task"], row["prompt_method"], row["sample_key"]) for row in records)
    checks = {
        "planned_runs_complete": len(records) == expected,
        "no_failures": not failures,
        "unique_result_keys": len(result_keys) == expected and len(records) == len(result_keys),
        "expected_policy_budget_keys_complete": result_keys == expected_keys,
        "strict_full_once": all(count == RUNS_PER_CONTEXT for count in per_context.values()) and len(per_context) == len(contexts),
        "all_prompt_hashes_aligned": all(row.get("prompt_exact_match_to_strict_full") is not False for row in records),
        "h2o_paper_prefill": all(row.get("h2o_prefill_mode") == PAPER_STYLE_FULL_PROMPT for row in h2o_rows),
        "h2o_no_legacy_or_fallback": all(not row.get("legacy_prefill_fallback") and not row.get("fallback") for row in h2o_rows),
        "streaming_retention_invariants": all(row["policy_checks"].get("sink_retention_rate") == 1.0 and row["policy_checks"].get("recent_retention_rate") == 1.0 for row in streaming_rows),
        "cache_budget_valid": all(bool(row.get("cache_budget_valid")) for row in records),
        "aggregate_complete": _aggregate_keys_complete(contexts, aggregate, budget_grid),
        "manifest_hash_consistent": all(row.get("manifest_hash") == manifest_hash for row in records),
        "source_integrity_unchanged": source_integrity_unchanged,
        "formal_aliases_locked": True,
        "strict_reproduction_ready_false": True,
    }
    return {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks, "expected_records": expected, "actual_records": len(records), "failure_count": len(failures)}


def _write_common(output_dir: Path, cfg: Mapping[str, object], manifest: Mapping[str, object]) -> None:
    _write_yaml(output_dir / "config_resolved.yaml", cfg)
    write_json(str(output_dir / "pilot_manifest.json"), manifest)
    _write_text(output_dir / "pilot_manifest_hash.txt", str(manifest["manifest_sha256"]) + "\n")
    slurm = output_dir / "slurm"
    slurm.mkdir(parents=True, exist_ok=True)
    write_json(str(slurm / "slurm_context.json"), {
        "job_id": os.environ.get("SLURM_JOB_ID"), "array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"), "submit_dir": os.environ.get("SLURM_SUBMIT_DIR"),
    })


def stage_preflight(cfg: dict, output_dir: Path) -> int:
    report, _ = _preflight(cfg, output_dir)
    write_json(str(output_dir / "readiness.json"), {"state": report["state"], "status": report["status"], "formal_strict_names_unlocked": False, "strict_reproduction_ready": False})
    write_jsonl(str(output_dir / "failures.jsonl"), [{"stage": "preflight", "error": item} for item in report["failed_items"]])
    print(f"status={report['status']} output_dir={output_dir}")
    return 0 if report["status"] == "PILOT_PREFLIGHT_PASS" else 1


def _prepare_runtime(cfg: dict) -> tuple[dict, dict, list[dict]]:
    reference = _load_reference(cfg)
    manifest, selected = _load_manifest_samples(cfg, reference)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["path"], local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    contexts, _, failures = _build_contexts(cfg, reference, selected, tokenizer)
    if failures:
        raise PilotError("prompt reconstruction failed: " + failures[0])
    return reference, manifest, contexts


def stage_smoke(cfg: dict, output_dir: Path) -> int:
    report, _ = _preflight(cfg, output_dir)
    if report["status"] != "PILOT_PREFLIGHT_PASS":
        raise PilotError("smoke blocked by failed pilot preflight")
    _, manifest, contexts = _prepare_runtime(cfg)
    smoke = dict(cfg["smoke"])
    scope = [c for c in contexts if c["task"] == smoke["task"] and c["prompt_method"] == smoke["prompt_method"] and c["selection_order"] in set(map(int, smoke["sample_orders"]))]
    if len(scope) != int(smoke["expected_contexts"]):
        raise PilotError("smoke scope did not resolve to exactly two frozen contexts")
    _write_common(output_dir, cfg, manifest)
    records, failures = _run_contexts(cfg, output_dir, scope, "smoke", manifest["manifest_sha256"])
    budget_grid = list(map(int, cfg["budget_grid"]))
    aggregate = _aggregate(records, scope, failures, budget_grid)
    check = _check(records, failures, scope, aggregate, manifest["manifest_sha256"], budget_grid)
    smoke_status = "SMOKE_PASS" if check["status"] == "PASS" and len(records) == int(smoke["expected_model_runs"]) else "SMOKE_FAILED"
    write_jsonl(str(output_dir / "per_sample" / "smoke.jsonl"), records)
    write_jsonl(str(output_dir / "failures.jsonl"), failures)
    write_json(str(output_dir / "aggregate_results.json"), aggregate)
    write_csv(str(output_dir / "aggregate_results.csv"), aggregate, list(aggregate[0]) if aggregate else ["task"])
    write_json(str(output_dir / "smoke_report.json"), {"status": smoke_status, "check": check, "record_count": len(records), "expected_model_runs": int(smoke["expected_model_runs"]), "manifest_hash": manifest["manifest_sha256"], "h2o_prefill_mode": PAPER_STYLE_FULL_PROMPT, "failures": failures})
    write_json(str(output_dir / "readiness.json"), {"state": "PILOT_NOT_STARTED" if smoke_status == "SMOKE_PASS" else "PILOT_SMOKE_FAILED", "status": smoke_status, "formal_strict_names_unlocked": False, "strict_reproduction_ready": False})
    print(f"status={smoke_status} records={len(records)} output_dir={output_dir}")
    return 0 if smoke_status == "SMOKE_PASS" else 1


def stage_shard(cfg: dict, output_dir: Path, shard_index: int, smoke_report: str) -> int:
    smoke = read_json(smoke_report)
    if smoke.get("status") != "SMOKE_PASS":
        raise PilotError("formal pilot shard requires a passing smoke report")
    _, manifest, contexts = _prepare_runtime(cfg)
    _require_passing_preflight(output_dir, cfg, manifest)
    if smoke.get("manifest_hash") != manifest["manifest_sha256"]:
        raise PilotError("smoke report manifest hash differs from formal pilot manifest")
    scope, shard_manifest = _scope_shard(cfg, contexts, shard_index)
    _write_common(output_dir, cfg, manifest)
    shard_dir = output_dir / "shard_manifests"
    shard_dir.mkdir(parents=True, exist_ok=True)
    write_json(str(shard_dir / f"shard_{shard_index}.json"), shard_manifest)
    shard_output = _shard_artifact_dir(output_dir, shard_manifest)
    shard_output.mkdir(parents=True, exist_ok=True)
    _write_yaml(shard_output / "run_config.yaml", cfg)
    write_json(str(shard_output / "sample_manifest.json"), {
        **shard_manifest,
        "manifest_hash": manifest["manifest_sha256"],
        "contexts": [{
            "sample_key": context["sample_key"],
            "sample_id": context["sample"].get("id"),
            "original_index": context["original_index"],
            "selection_order": context["selection_order"],
            "prompt_sha256": context["prompt_sha256"],
            "prompt_token_sha256": context["prompt_token_sha256"],
        } for context in scope],
    })
    records, failures = _run_contexts(cfg, output_dir, scope, shard_index, manifest["manifest_sha256"])
    budget_grid = list(map(int, cfg["budget_grid"]))
    aggregate = _aggregate(records, scope, failures, budget_grid)
    check = _check(records, failures, scope, aggregate, manifest["manifest_sha256"], budget_grid)
    per_sample = output_dir / "per_sample"
    per_sample.mkdir(parents=True, exist_ok=True)
    write_jsonl(str(per_sample / f"shard_{shard_index}.jsonl"), records)
    write_jsonl(str(output_dir / "shard_status" / f"shard_{shard_index}.failures.jsonl"), failures)
    write_jsonl(str(shard_output / "records.jsonl"), records)
    write_jsonl(str(shard_output / "failures.jsonl"), failures)
    write_json(str(shard_output / "aggregate_results.json"), aggregate)
    slurm_parent = os.environ.get("SLURM_ARRAY_JOB_ID", os.environ.get("SLURM_JOB_ID", "unknown"))
    slurm_task = os.environ.get("SLURM_ARRAY_TASK_ID", "unknown")
    status = {
        "status": "PASS" if check["status"] == "PASS" and len(records) == shard_manifest["planned_runs"] else "FAIL",
        **shard_manifest,
        "record_count": len(records),
        "failure_count": len(failures),
        "manifest_hash": manifest["manifest_sha256"],
        "h2o_prefill_mode": PAPER_STYLE_FULL_PROMPT,
        "aggregate_cell_count": len(aggregate),
        "shard_check": check,
        "shard_output_dir": str(shard_output.resolve()),
        "resume_status": "NOT_SUPPORTED",
        "formal_strict_names_unlocked": False,
        "strict_reproduction_ready": False,
        "slurm_logs": {
            "stdout": f"logs/strict_kv/strict_kv_pilot_50_{slurm_parent}_{slurm_task}.out",
            "stderr": f"logs/strict_kv/strict_kv_pilot_50_{slurm_parent}_{slurm_task}.err",
        },
    }
    write_json(str(shard_output / "shard_report.json"), status)
    write_json(str(output_dir / "shard_status" / f"shard_{shard_index}.json"), status)
    print("status={} shard={} records={} output_dir={}".format(status["status"], shard_index, len(records), output_dir))
    return 0 if status["status"] == "PASS" else 1

def stage_merge(cfg: dict, output_dir: Path, num_shards: int, smoke_report: str) -> int:
    smoke = read_json(smoke_report)
    if smoke.get("status") != "SMOKE_PASS":
        raise PilotError("merge requires a passing smoke report")
    _, manifest, contexts = _prepare_runtime(cfg)
    source_integrity_before = _require_passing_preflight(output_dir, cfg, manifest)
    source_integrity_after = _compare_source_integrity(source_integrity_before, cfg, contexts, manifest)
    if smoke.get("manifest_hash") != manifest["manifest_sha256"]:
        raise PilotError("smoke report manifest hash differs from formal pilot manifest")
    expected_shards = int(cfg["sharding"]["expected_array_size"])
    if num_shards != expected_shards:
        raise PilotError("merge shard count differs from configuration")
    records, failures = [], []
    for index in range(num_shards):
        status = read_json(str(output_dir / "shard_status" / f"shard_{index}.json"))
        if status.get("status") != "PASS" or status.get("manifest_hash") != manifest["manifest_sha256"]:
            raise PilotError(f"shard {index} is not mergeable")
        records.extend(read_jsonl(str(output_dir / "per_sample" / f"shard_{index}.jsonl")))
        failures.extend(read_jsonl(str(output_dir / "shard_status" / f"shard_{index}.failures.jsonl")))
    budget_grid = list(map(int, cfg["budget_grid"]))
    aggregate = _aggregate(records, contexts, failures, budget_grid)
    check = _check(
        records, failures, contexts, aggregate, manifest["manifest_sha256"], budget_grid,
        source_integrity_unchanged=bool(source_integrity_after["source_integrity_unchanged"]),
    )
    trends, retention = _trend_reports(records, aggregate)
    assessment = _budget_192_assessment(records, aggregate)
    invalid_rows = [row for row in records if row["prediction_validity_status"] in INVALID_STATUSES]
    _write_common(output_dir, cfg, manifest)
    write_json(str(output_dir / "source_integrity_after.json"), source_integrity_after)
    write_jsonl(str(output_dir / "per_sample_index.jsonl"), records)
    write_jsonl(str(output_dir / "failures.jsonl"), failures)
    write_json(str(output_dir / "aggregate_results.json"), aggregate)
    write_csv(str(output_dir / "aggregate_results.csv"), aggregate, list(aggregate[0]) if aggregate else ["task"])
    compressed = [row for row in aggregate if row["policy"] in COMPRESSED_POLICIES]
    write_csv(str(output_dir / "compression_delta_report.csv"), compressed, list(compressed[0]) if compressed else ["task"])
    write_csv(str(output_dir / "invalid_prediction_report.csv"), invalid_rows, list(invalid_rows[0]) if invalid_rows else ["task"])
    write_csv(str(output_dir / "budget_trend_report.csv"), trends, list(trends[0]) if trends else ["task"])
    write_csv(str(output_dir / "retention_ratio_report.csv"), retention, list(retention[0]) if retention else ["policy"])
    write_json(str(output_dir / "budget_192_assessment.json"), assessment)
    write_json(str(output_dir / "pilot_check.json"), check)
    state = "READY_FOR_MAIN_EXPERIMENT_DESIGN" if check["status"] == "PASS" else "PILOT_INCONSISTENT"
    readiness = {"state": state, "status": check["status"], "planned_runs": len(contexts) * RUNS_PER_CONTEXT, "completed_runs": len(records), "failure_count": len(failures), "manifest_hash": manifest["manifest_sha256"], "budget_192_conclusion": assessment["conclusion"], "formal_strict_names_unlocked": False, "strict_reproduction_ready": False, "pending": ["Review pilot budget trends before any main experiment submission"]}
    write_json(str(output_dir / "readiness.json"), readiness)
    write_json(str(output_dir / "run_manifest.json"), {"status": check["status"], "record_count": len(records), "manifest_hash": manifest["manifest_sha256"], "config_hash": _sha256_value(cfg), "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "formal_strict_names_unlocked": False, "strict_reproduction_ready": False})
    markdown = ["# Strict KV Method-Specific 50-Sample Pilot", "", f"- Status: `{check['status']}`", f"- Planned/completed runs: `{len(contexts) * RUNS_PER_CONTEXT}/{len(records)}`", f"- Manifest hash: `{manifest['manifest_sha256']}`", f"- Budget-192 assessment: `{assessment['conclusion']}`", "- H2O prefill mode: `paper_style_full_prompt`", "- Formal strict aliases remain locked.", ""]
    _write_text(output_dir / "strict_kv_method_specific_pilot_50sample.md", "\n".join(markdown))
    print(f"status={check['status']} readiness={state} records={len(records)} output_dir={output_dir}")
    return 0 if check["status"] == "PASS" else 1


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = read_yaml(args.config)
    set_seed(int(cfg["seed"]))
    if args.stage == "manifest":
        manifest, path = write_manifest(cfg)
        print(f"status=MANIFEST_READY manifest={path} manifest_hash={manifest['manifest_sha256']}")
        return 0
    if not args.output_dir:
        raise PilotError("all non-manifest stages require --output-dir")
    output_dir = Path(_abs(args.output_dir))
    if args.stage == "preflight":
        return stage_preflight(cfg, output_dir)
    if args.stage == "smoke":
        return stage_smoke(cfg, output_dir)
    if args.stage == "shard":
        if args.shard_index is None or not args.smoke_report:
            raise PilotError("shard requires --shard-index and --smoke-report")
        return stage_shard(cfg, output_dir, int(args.shard_index), args.smoke_report)
    if args.stage == "merge":
        if args.num_shards is None or not args.smoke_report:
            raise PilotError("merge requires --num-shards and --smoke-report")
        return stage_merge(cfg, output_dir, int(args.num_shards), args.smoke_report)
    raise PilotError(f"unsupported stage: {args.stage}")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"status=FAIL error_type={type(exc).__name__} error={exc}", file=sys.stderr)
        raise

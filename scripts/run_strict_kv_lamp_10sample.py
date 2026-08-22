"""Run the strict KV 10-sample LaMP sanity through the frozen prompt baseline path.

This entry point intentionally keeps strict candidate generation separate from the
legacy approximate KV-policy interface. It is stage-gated: dry-run never loads
the model, smoke runs exactly one task/method/sample across all strict policies,
and sanity is an explicit later invocation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import traceback
from collections import defaultdict
from statistics import mean
from typing import Dict, Iterable, List, Optional, Tuple

import torch

from scripts import run_kv_robustness_pilot_v2 as frozen_pilot
from scripts import run_proper_prompt_baselines_fullkv_main_v2 as frozen_v2
from scripts import run_proper_prompt_baselines_fullkv_sanity as fullkv_base
from src.data.lamp_loader import LAMP2_CATEGORIES, normalize_task, task_type
from src.evaluation.metrics import main_metric, metric_direction, parse_prediction
from src.kv.strict_backend.cache_state import (
    FULL_KV_STRICT_BACKEND,
    H2O_STRICT_CANDIDATE,
    STREAMINGLLM_STRICT_CANDIDATE,
)
from src.kv.strict_backend.generation_loop import StrictQwenGenerationBackend, encode_chat_prompt
from src.kv.strict_backend.readiness import StrictReadinessState, normalize_readiness_state
from src.prompt_baselines.prompt_baseline_registry import build_prompt, resolve_prompt_method
from src.prompt_baselines.prompt_templates import task_instruction
from src.stage_b.artifact_consumer import PRIMARY_METHODS as STAGE_B_PRIMARY_METHODS
from src.utils.io import ensure_dir, read_json, read_jsonl, read_yaml, timestamp_id, write_csv, write_json, write_jsonl
from src.utils.seed import set_seed


TASKS = ["LaMP-1", "LaMP-2", "LaMP-3", "LaMP-4", "LaMP-5", "LaMP-7"]
# Legacy Stage C behavior remains frozen at these three methods.
PROMPT_METHODS = ["no_profile", "rag", "proper_style_pag"]
# Stage B artifact-first plans recognize the frozen four-method registry without
# changing the legacy dynamic prompt-construction path.
ARTIFACT_PROMPT_METHODS = list(STAGE_B_PRIMARY_METHODS)
POLICIES = [
    FULL_KV_STRICT_BACKEND,
    STREAMINGLLM_STRICT_CANDIDATE,
    H2O_STRICT_CANDIDATE,
]


class StrictLampSanityError(RuntimeError):
    """Raised when an end-to-end strict-LaMP invariant is violated."""


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run strict KV 10-sample LaMP sanity stages.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", required=True, choices=["dry-run", "smoke", "sanity"])
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--task-filter", choices=TASKS)
    parser.add_argument("--prompt-method-filter", choices=ARTIFACT_PROMPT_METHODS)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="Rebuild Stage C reports from existing per-sample artifacts without loading the model.")
    parser.add_argument("--target-output-dir", default=None)
    return parser.parse_args(argv)


def _canonical_json(value) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def _sha256(value) -> str:
    if not isinstance(value, str):
        value = _canonical_json(value)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sample_key(sample_id, user_id) -> str:
    return _canonical_json([str(sample_id or ""), str(user_id or "")])


def _abs_path(value: str) -> str:
    return value if os.path.isabs(value) else os.path.abspath(value)


def _write_text(path: str, text: str) -> None:
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def _write_yaml(path: str, value: dict) -> None:
    import yaml

    ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(value, handle, sort_keys=False, allow_unicode=False)


def _dtype(name: str):
    normalized = str(name or "bfloat16").lower()
    if normalized == "bfloat16":
        return torch.bfloat16
    if normalized in {"float16", "fp16"}:
        return torch.float16
    if normalized in {"float32", "fp32"}:
        return torch.float32
    raise ValueError(f"Unsupported model dtype: {name}")


def _mean(values: Iterable[object]) -> Optional[float]:
    numbers = [float(value) for value in values if value not in (None, "")]
    return round(mean(numbers), 6) if numbers else None


def _metric_scores_equivalent(expected: Optional[float], reconstructed: Optional[float]) -> bool:
    """Treat an unavailable metric on both paths as a reproducible outcome."""
    if expected is None or reconstructed is None:
        return expected is None and reconstructed is None
    return abs(float(expected) - float(reconstructed)) <= 1e-9


def _max(values: Iterable[object]) -> Optional[float]:
    numbers = [float(value) for value in values if value not in (None, "")]
    return round(max(numbers), 6) if numbers else None


def _policy_config(cfg: dict) -> dict:
    strict = dict(cfg.get("strict_backend") or {})
    budget = int(strict["kv_budget"])
    sink_size = int(strict["sink_size"])
    heavy_budget = int(strict["heavy_budget"])
    recent_budget = int(strict["recent_budget"])
    if sink_size < 1 or sink_size >= budget:
        raise StrictLampSanityError("StreamingLLM sink_size must leave at least one recent slot")
    if heavy_budget < 1 or recent_budget < 1 or heavy_budget + recent_budget != budget:
        raise StrictLampSanityError("H2O heavy_budget + recent_budget must equal kv_budget")
    return {
        "kv_budget": budget,
        "sink_size": sink_size,
        "recent_size": budget - sink_size,
        "heavy_budget": heavy_budget,
        "recent_budget": recent_budget,
        "h2o_gqa_aggregation": str(strict.get("h2o_gqa_aggregation", "mean")),
        "prefill_mode": str(strict.get("prefill_mode", "tokenwise_online")),
    }


def _generation_config(cfg: dict) -> dict:
    generation = dict(cfg.get("generation") or {})
    if bool(generation.get("do_sample", False)):
        raise StrictLampSanityError("strict 10-sample LaMP sanity requires greedy decoding")
    if int(generation.get("batch_size", 1)) != 1:
        raise StrictLampSanityError("strict 10-sample LaMP sanity requires batch_size=1")
    if float(generation.get("temperature", 0.0)) != 0.0:
        raise StrictLampSanityError("strict 10-sample LaMP sanity requires temperature=0")
    return {
        "max_new_tokens": int(generation["max_new_tokens"]),
        "top_k_logits": int(generation.get("top_k_logits", 5)),
        "do_sample": False,
        "temperature": 0.0,
        "batch_size": 1,
        "stopping": "eos_or_max_new_tokens",
    }


def _micro_readiness(cfg: dict) -> dict:
    path = _abs_path(str(cfg["micro_readiness_path"]))
    if not os.path.exists(path):
        raise FileNotFoundError(f"Qwen micro readiness artifact is missing: {path}")
    raw = read_json(path)
    state = normalize_readiness_state(raw.get("state", "CANDIDATE_ONLY"))
    passed = bool(raw.get("calibration_passed")) and bool(raw.get("micro_sanity_passed"))
    if state != StrictReadinessState.READY_FOR_10SAMPLE_LAMP_SANITY or not passed:
        raise StrictLampSanityError(
            f"Qwen micro readiness does not permit 10-sample LaMP sanity: state={state.value}, passed={passed}"
        )
    if bool(raw.get("formal_strict_names_unlocked")) or bool(raw.get("strict_reproduction_ready")):
        raise StrictLampSanityError("micro readiness must not unlock formal strict policy names")
    return {
        "path": path,
        "historical_state": raw.get("state"),
        "normalized_state": state.value,
        "calibration_passed": True,
        "micro_sanity_passed": True,
        "formal_strict_names_unlocked": False,
    }


def _stage_c_static_preflight(
    cfg: dict,
    manifest: dict,
    manifest_hash: str,
    target_output_dir: str,
    task_filter: Optional[str],
    prompt_method_filter: Optional[str],
    *,
    require_new_output: bool,
) -> dict:
    """Validate immutable Stage C inputs without loading the Qwen model."""
    checks = []

    def add(name: str, passed: bool, note: str = "") -> None:
        checks.append({"name": name, "status": "PASS" if passed else "FAIL", "note": note})

    expected_contexts = len(TASKS) * len(PROMPT_METHODS) * 10
    active_contexts = 10 if task_filter and prompt_method_filter else expected_contexts
    target = _abs_path(target_output_dir)
    if require_new_output:
        add("new_timestamped_output_dir", not os.path.exists(target), target)
    else:
        add("empty_shard_output_dir", not os.path.exists(target) or not os.listdir(target), target)

    add("task_list_matches_stage_a", list(cfg.get("tasks") or []) == TASKS)
    add("prompt_methods_match_stage_a", list(cfg.get("prompt_methods") or []) == PROMPT_METHODS)
    add("policies_match_strict_candidate_matrix", list(cfg.get("policies") or []) == POLICIES)
    add("window_kv_excluded", "window_kv" not in set(cfg.get("policies") or []))
    add("max_samples_is_ten", int(cfg.get("max_samples_per_task", 0)) == 10)
    generation = dict(cfg.get("generation") or {})
    add("greedy_batch_one", not bool(generation.get("do_sample", False)) and float(generation.get("temperature", 0.0)) == 0.0 and int(generation.get("batch_size", 1)) == 1)
    add("sdpa_strict_backend", str((cfg.get("model") or {}).get("attn_implementation", "")).lower() == "sdpa")
    fail_loud = dict(cfg.get("fail_loud") or {})
    add("formal_names_locked", not bool(fail_loud.get("unlock_formal_strict_registry_names")) and not bool(fail_loud.get("strict_reproduction_ready")))
    add("resume_disabled", not bool((cfg.get("resume") or {}).get("enabled")))
    add("shard_filter_complete", (task_filter is None and prompt_method_filter is None) or (task_filter in TASKS and prompt_method_filter in PROMPT_METHODS), "task={}, method={}".format(task_filter, prompt_method_filter))
    add("frozen_sdpa_anchor_present", os.path.isdir(_abs_path(str(cfg.get("frozen_v2_reference_root", "")))))

    embedded_hash = _manifest_hash(manifest)
    add("manifest_hash_valid", manifest.get("manifest_sha256") == embedded_hash == manifest_hash)
    add("manifest_task_list_matches", set((manifest.get("tasks") or {}).keys()) == set(TASKS))
    add("manifest_prompt_methods_match", list(manifest.get("prompt_methods") or []) == PROMPT_METHODS)
    manifest_counts = []
    for task in TASKS:
        entry = (manifest.get("tasks") or {}).get(task) or {}
        samples = list(entry.get("samples") or [])
        keys = [sample.get("sample_key") for sample in samples]
        manifest_counts.append(len(samples) == 10 and int(entry.get("selected_count", -1)) == 10 and len(keys) == len(set(keys)) == 10)
    add("manifest_has_ten_fixed_samples_per_task", all(manifest_counts), "expected_contexts={}".format(expected_contexts))

    stage_a_dir = _abs_path(str(cfg.get("stage_a_output_dir", "")))
    stage_a_hash_path = os.path.join(stage_a_dir, "sample_manifest_hash.txt")
    stage_a_dry_run_path = os.path.join(stage_a_dir, "dry_run_report.json")
    stage_a_manifest_path = os.path.join(stage_a_dir, "sample_manifest.json")
    stage_a_hash = None
    if os.path.exists(stage_a_hash_path):
        with open(stage_a_hash_path, "r", encoding="utf-8") as handle:
            stage_a_hash = handle.read().strip()
    add("stage_a_manifest_hash_matches", stage_a_hash == manifest_hash, stage_a_hash or "missing")
    stage_a_dry_run = read_json(stage_a_dry_run_path) if os.path.exists(stage_a_dry_run_path) else {}
    stage_a_manifest = read_json(stage_a_manifest_path) if os.path.exists(stage_a_manifest_path) else {}
    add("stage_a_dry_run_passed", stage_a_dry_run.get("status") == "PASS")
    add("stage_a_context_count_matches", len(stage_a_dry_run.get("context_rows") or []) == expected_contexts)
    add("stage_a_manifest_content_matches", stage_a_manifest.get("manifest_sha256") == manifest_hash)

    readiness_path = _abs_path(str(cfg.get("stage_c_readiness_path", "")))
    readiness = read_json(readiness_path) if os.path.exists(readiness_path) else {}
    add("stage_c_readiness_gate_passed", readiness.get("status") == "PASS" and readiness.get("readiness_state") == "READY_FOR_STAGE_C_10SAMPLE_LAMP" and bool(readiness.get("stage_c_submission_allowed")))
    add("readiness_keeps_formal_names_locked", not bool(readiness.get("formal_strict_names_unlocked")) and not bool(readiness.get("strict_reproduction_ready")))

    status = "PASS" if all(item["status"] == "PASS" for item in checks) else "FAIL"
    return {
        "status": status,
        "state": "STAGE_C_SUBMITTED" if status == "PASS" else "PREFLIGHT_FAILED",
        "checks": checks,
        "failed_items": [item for item in checks if item["status"] == "FAIL"],
        "config_hash": _sha256(cfg),
        "manifest_hash": manifest_hash,
        "stage_a_output_dir": stage_a_dir,
        "stage_c_readiness_path": readiness_path,
        "target_output_dir": target,
        "expected_contexts": expected_contexts,
        "active_contexts": active_contexts,
        "planned_model_runs": active_contexts * len(POLICIES),
        "task_filter": task_filter,
        "prompt_method_filter": prompt_method_filter,
        "strict_full_reference": FULL_KV_STRICT_BACKEND,
        "frozen_sdpa_anchor_role": "diagnostic_only_not_strict_compression_reference",
    }


def _manifest_hash(manifest: dict) -> str:
    canonical = dict(manifest)
    canonical.pop("manifest_sha256", None)
    return _sha256(canonical)


def _build_manifest(cfg: dict, reference: dict) -> dict:
    sample_limit = int(cfg["max_samples_per_task"])
    tasks = [normalize_task(task) for task in cfg["tasks"]]
    payload = {
        "schema_version": 1,
        "status": "READY",
        "selection_rule": "first_valid_frozen_v2_locked_samples_in_reference_order",
        "selection_reason": "Reuse the first valid samples from the frozen v2 reference order; selection is independent of policy and outcome.",
        "frozen_v2_reference_root": reference["root"],
        "frozen_v2_reference_manifest_sha256": _sha256(reference["manifest"]),
        "split": cfg["split"],
        "split_type": cfg["split_type"],
        "seed": int(cfg["seed"]),
        "max_samples_per_task": sample_limit,
        "prompt_methods": list(cfg["prompt_methods"]),
        "tasks": {},
    }
    for task in tasks:
        locked, reference_rows = frozen_pilot._load_locked_samples(cfg, reference, task)
        selected = []
        for original_index, (sample, reference_row) in enumerate(zip(locked, reference_rows)):
            sample_id = str(sample.get("id", sample.get("sample_id", "")))
            user_id = str(sample.get("user_id", ""))
            if not sample_id or not user_id or not str(sample.get("target", "")).strip() or not str(sample.get("query", "")).strip():
                continue
            selected.append({
                "task": task,
                "split": cfg["split"],
                "split_type": cfg["split_type"],
                "sample_id": sample_id,
                "user_id": user_id,
                "sample_key": _sample_key(sample_id, user_id),
                "original_index": original_index,
                "target_sha256": reference_row["target_sha256"],
                "query_sha256": reference_row["query_sha256"],
                "history_item_count": len(sample.get("profile", []) or []),
                "frozen_v2_present": True,
                "prompt_methods": list(cfg["prompt_methods"]),
                "selection_reason": "first valid frozen-v2-locked sample in frozen reference order",
            })
            if len(selected) >= sample_limit:
                break
        payload["tasks"][task] = {
            "available_frozen_samples": len(locked),
            "selected_count": len(selected),
            "requested_max_samples": sample_limit,
            "samples": selected,
        }
    payload["manifest_sha256"] = _manifest_hash(payload)
    return payload


def _load_or_create_manifest(cfg: dict, reference: dict, stage: str) -> Tuple[dict, Dict[str, List[dict]], str, str]:
    manifest_path = _abs_path(str(cfg["sample_manifest_path"]))
    manifest = read_json(manifest_path) if os.path.exists(manifest_path) else {"status": "UNINITIALIZED"}
    if manifest.get("status") == "UNINITIALIZED":
        if stage != "dry-run":
            raise StrictLampSanityError("sample manifest is uninitialized; run Stage A dry-run before smoke or sanity")
        manifest = _build_manifest(cfg, reference)
        write_json(manifest_path, manifest)
    expected_hash = _manifest_hash(manifest)
    if manifest.get("manifest_sha256") != expected_hash:
        raise StrictLampSanityError("sample manifest hash mismatch")
    if manifest.get("frozen_v2_reference_root") != reference["root"]:
        raise StrictLampSanityError("sample manifest points to a different frozen v2 reference")
    if manifest.get("split") != cfg["split"] or manifest.get("split_type") != cfg["split_type"]:
        raise StrictLampSanityError("sample manifest split differs from the configured frozen split")
    if list(manifest.get("prompt_methods") or []) != list(cfg["prompt_methods"]):
        raise StrictLampSanityError("sample manifest prompt-method list differs from configuration")

    selected_by_task: Dict[str, List[dict]] = {}
    for task in [normalize_task(value) for value in cfg["tasks"]]:
        locked, _ = frozen_pilot._load_locked_samples(cfg, reference, task)
        by_key = {
            _sample_key(sample.get("id", sample.get("sample_id", "")), sample.get("user_id", "")): sample
            for sample in locked
        }
        task_manifest = (manifest.get("tasks") or {}).get(task)
        if not task_manifest:
            raise StrictLampSanityError(f"sample manifest has no task entry for {task}")
        records = list(task_manifest.get("samples") or [])
        if len(records) > int(cfg["max_samples_per_task"]):
            raise StrictLampSanityError(f"sample manifest exceeds max_samples_per_task for {task}")
        seen = set()
        selected = []
        for record in records:
            key = record.get("sample_key")
            if not key or key in seen:
                raise StrictLampSanityError(f"sample manifest has a missing or duplicate key for {task}")
            seen.add(key)
            sample = by_key.get(key)
            if sample is None:
                raise StrictLampSanityError(f"manifest sample is absent from frozen-locked data: {task}/{key}")
            current = frozen_pilot._current_sample_entry(sample)
            if current["target_sha256"] != record.get("target_sha256") or current["query_sha256"] != record.get("query_sha256"):
                raise StrictLampSanityError(f"manifest content hash changed for {task}/{key}")
            selected_sample = dict(sample)
            selected_sample["_strict_manifest_original_index"] = int(record.get("original_index", -1))
            selected.append(selected_sample)
        selected_by_task[task] = selected
    return manifest, selected_by_task, manifest_path, expected_hash


def _candidate_labels(task: str, sample: dict) -> List[str]:
    if task != "LaMP-1":
        return []
    return re.findall(r"(\[[^\]]+\])\s*:", str(sample.get("query", "")))


def _allowed_labels(task: str, sample: dict) -> List[str]:
    if task == "LaMP-1":
        return _candidate_labels(task, sample)
    if task == "LaMP-2":
        return list(LAMP2_CATEGORIES)
    if task == "LaMP-3":
        return ["1", "2", "3", "4", "5"]
    return []


def _prompt_semantic_failures(task: str, method: str, sample: dict, build: dict, instruction: str) -> List[str]:
    failures = []
    history = str(build.get("history_text", ""))
    profile = str(build.get("profile", ""))
    if method == "no_profile" and (history.strip() or profile.strip()):
        failures.append("no_profile injected user history or profile")
    if method == "rag" and profile.strip():
        failures.append("rag injected a generated profile")
    if method == "proper_style_pag":
        retrieved = list(build.get("retrieved_history_ids") or [])
        if not profile.strip():
            failures.append("proper_style_pag has no rich profile")
        if len(retrieved) > 1:
            failures.append("proper_style_pag retrieved more than top-1 history")
        if sample.get("profile") and len(retrieved) != 1:
            failures.append("proper_style_pag did not use top-1 retrieval on non-empty history")
    if task == "LaMP-1":
        forbidden = ["user selected citation:", "user cited paper:", "citation decision:"]
        text = f"{history}\n{profile}".lower()
        found = [phrase for phrase in forbidden if phrase in text]
        if found:
            failures.append("LaMP-1 fake citation decision history: " + ", ".join(found))
    if task == "LaMP-2":
        low = instruction.lower()
        if "which tag does this movie" in low or "movie description" in low:
            failures.append("LaMP-2 regressed from local article/news classification")
    if task == "LaMP-7" and "next tweet" in instruction.lower():
        failures.append("LaMP-7 regressed to next-tweet generation")
    return failures


def _build_prompt_contexts(
    cfg: dict,
    reference: dict,
    selected_by_task: Dict[str, List[dict]],
    tokenizer,
) -> Tuple[List[dict], dict, List[str]]:
    contexts = []
    profile_checks = {}
    failures = []
    max_context = int(cfg.get("max_context_tokens", 32768))
    for task in [normalize_task(value) for value in cfg["tasks"]]:
        selected = selected_by_task[task]
        profiles_by_method, task_profile_checks = frozen_pilot._load_profile_caches(cfg, reference, task, selected)
        profile_checks[task] = task_profile_checks
        for method in cfg["prompt_methods"]:
            spec = resolve_prompt_method(method, cfg)
            if spec.display_name != method:
                failures.append(f"{task}/{method}: registry resolved to {spec.display_name}")
                continue
            method_cfg = frozen_v2._method_cfg(cfg, task, method)
            debug_prompts = frozen_pilot._reference_debug_prompts(reference, task, method)
            for manifest_index, sample in enumerate(selected):
                build = build_prompt(spec, sample, task, method_cfg, profiles_by_method.get(method, {}))
                prompt = str(build["prompt"])
                instruction = task_instruction(task, sample, method_cfg)
                leak, gold_candidate = fullkv_base._gold_leak(task, instruction, sample.get("target", ""))
                encoded = encode_chat_prompt(tokenizer, prompt, torch.device("cpu"))
                prompt_ids = [int(value) for value in encoded["input_ids"][0].tolist()]
                key = _sample_key(sample.get("id", sample.get("sample_id", "")), sample.get("user_id", ""))
                frozen_prompt = debug_prompts.get(key)
                semantic = _prompt_semantic_failures(task, method, sample, build, instruction)
                if leak:
                    semantic.append("gold leakage in current instruction")
                if task == "LaMP-1" and not gold_candidate:
                    semantic.append("LaMP-1 gold label is not restricted to current candidate list")
                if frozen_prompt is None:
                    semantic.append("frozen v2 debug prompt is missing for selected sample")
                elif frozen_prompt != prompt:
                    semantic.append("prompt differs from frozen v2 debug prompt")
                if len(prompt_ids) > max_context:
                    semantic.append(f"prompt length {len(prompt_ids)} exceeds configured context limit {max_context}")
                if semantic:
                    failures.extend(f"{task}/{method}/{key}: {item}" for item in semantic)
                contexts.append({
                    "task": task,
                    "prompt_method": method,
                    "manifest_index": manifest_index,
                    "original_index": int(sample.get("_strict_manifest_original_index", manifest_index)),
                    "sample": sample,
                    "sample_key": key,
                    "build": build,
                    "raw_prompt": prompt,
                    "rendered_prompt": encoded["rendered_prompt"],
                    "prompt_token_ids": prompt_ids,
                    "prompt_token_sha256": _sha256(prompt_ids),
                    "prompt_sha256": _sha256(prompt),
                    "instruction": instruction,
                    "candidate_labels": _candidate_labels(task, sample),
                    "pre_truncation_token_count": len(prompt_ids),
                    "post_truncation_token_count": len(prompt_ids),
                    "truncation_applied": False,
                    "frozen_v2_debug_prompt_match": frozen_prompt == prompt,
                    "gold_label_in_current_instruction": leak,
                    "gold_appears_only_as_candidate": gold_candidate,
                })
    return contexts, profile_checks, failures


def _dry_run_report(cfg: dict, contexts: List[dict], failures: List[str], manifest_hash: str, config_hash: str) -> dict:
    rows = []
    for context in contexts:
        build = context["build"]
        rows.append({
            "task": context["task"],
            "prompt_method": context["prompt_method"],
            "sample_id": context["sample"].get("id", context["sample"].get("sample_id")),
            "user_id": context["sample"].get("user_id"),
            "sample_key": context["sample_key"],
            "original_index": context["original_index"],
            "history_item_count": len(context["sample"].get("profile", []) or []),
            "selected_history_ids": list(build.get("selected_history_ids") or []),
            "retrieved_history_ids": list(build.get("retrieved_history_ids") or []),
            "prompt_token_count": len(context["prompt_token_ids"]),
            "pre_truncation_token_count": context["pre_truncation_token_count"],
            "post_truncation_token_count": context["post_truncation_token_count"],
            "truncation_applied": False,
            "prompt_sha256": context["prompt_sha256"],
            "prompt_token_sha256": context["prompt_token_sha256"],
            "frozen_v2_debug_prompt_match": context["frozen_v2_debug_prompt_match"],
            "metric": main_metric(task_type(context["task"])),
            "metric_direction": metric_direction(main_metric(task_type(context["task"]))),
        })
    by_task = defaultdict(int)
    for row in rows:
        by_task[row["task"]] += 1
    return {
        "status": "PASS" if not failures else "FAIL",
        "stage": "dry-run",
        "config_hash": config_hash,
        "manifest_hash": manifest_hash,
        "tasks": list(cfg["tasks"]),
        "prompt_methods": list(cfg["prompt_methods"]),
        "policies": list(cfg["policies"]),
        "context_rows": rows,
        "context_rows_per_task": dict(by_task),
        "failed_items": failures,
        "model_loaded": False,
        "strict_full_reference": FULL_KV_STRICT_BACKEND,
        "frozen_sdpa_anchor_role": "prompt_sample_diagnostic_only",
        "compression_reference_rule": "compressed policies compare only to full_kv_strict_backend",
    }


def _load_strict_model(cfg: dict):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_cfg = dict(cfg["model"])
    tokenizer = AutoTokenizer.from_pretrained(model_cfg["path"], local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["path"],
        torch_dtype=_dtype(model_cfg.get("dtype", "bfloat16")),
        device_map=model_cfg.get("device_map", "auto"),
        attn_implementation="sdpa",
        local_files_only=True,
        trust_remote_code=True,
    ).eval()
    backend_name = str(getattr(model.config, "_attn_implementation", "")).lower()
    if backend_name != "sdpa":
        raise StrictLampSanityError(f"strict backend requires SDPA, got {backend_name}")
    return model, tokenizer


def _first_divergence(reference: List[int], candidate: List[int]) -> Optional[int]:
    for index, (left, right) in enumerate(zip(reference, candidate)):
        if int(left) != int(right):
            return index
    if len(reference) != len(candidate):
        return min(len(reference), len(candidate))
    return None


def _metric_contribution(task: str, generated: str, gold: str) -> Optional[float]:
    try:
        values = fullkv_base._score(task, task_type(task), [generated], [gold])
        value = values.get(main_metric(task_type(task)))
        return None if value is None else float(value)
    except Exception:
        return None


def _parse_status(task: str, parsed: str, candidate_labels: List[str]) -> str:
    if not str(parsed).strip():
        return "empty"
    if task == "LaMP-1":
        return "valid_candidate" if parsed in candidate_labels else "unrecognized_candidate"
    if task == "LaMP-2":
        return "valid_category" if parsed in LAMP2_CATEGORIES else "unrecognized_category"
    if task == "LaMP-3":
        return "valid_rating" if parsed in {"1", "2", "3", "4", "5"} else "unrecognized_rating"
    return "ok"


def _parser_execution_succeeded(record: dict) -> bool:
    """Return true when the frozen parser produced a usable nonempty result."""
    parsed = str(record.get("parsed_prediction", "")).strip()
    return bool(parsed) and record.get("parse_status") not in {"empty", "parser_failure"}


def _parse_prediction_for_record(task: str, kind: str, raw: str, candidate_labels: List[str]) -> Tuple[str, str, Optional[str]]:
    try:
        parsed = parse_prediction(raw, task) if kind in {"classification", "rating_regression"} else raw
        return parsed, _parse_status(task, parsed, candidate_labels), None
    except Exception as exc:
        return "", "parser_failure", "{}: {}".format(type(exc).__name__, exc)


def _prediction_validity_status(task: str, kind: str, parsed: str, parse_status: str, gold: str) -> str:
    if parse_status in {"empty", "parser_failure"}:
        return "parser_failure"
    if parse_status.startswith("unrecognized_"):
        return "parsed_but_invalid_prediction"
    if kind in {"classification", "rating_regression"}:
        gold_parsed = parse_prediction(gold, task)
        return "valid_and_correct_prediction" if parsed == gold_parsed else "valid_but_incorrect_prediction"
    return "not_applicable_generation"


def _cache_diagnostics(result, policy: str) -> dict:
    snapshot = result.cache_snapshot
    trace = list(snapshot.get("position_trace") or [])
    lengths = [int(row.get("physical_length_after", 0)) for row in trace]
    eviction_rows = [row for row in trace if int(row.get("evicted", 0)) > 0]
    final_positions = snapshot.get("logical_positions")
    output = {
        "initial_cache_length": 0,
        "final_cache_length": int(snapshot.get("retained_length", 0)),
        "peak_cache_length": max(lengths) if lengths else 0,
        "eviction_count": int(snapshot.get("eviction_count", 0)),
        "eviction_step_count": int(snapshot.get("eviction_step_count", 0)),
        "first_eviction_step": int(eviction_rows[0]["logical_position"]) if eviction_rows else None,
        "final_retained_positions": final_positions,
        "budget_check": bool(result.policy_checks.get("cache_length_within_budget", policy == FULL_KV_STRICT_BACKEND)),
        "fallback_to_full_kv": False,
        "zero_score_fallback": False,
        "shared_index_fallback": False,
        "cache_position_trace": trace,
    }
    if policy == STREAMINGLLM_STRICT_CANDIDATE:
        output["streamingllm"] = {
            "sink_retention": result.policy_checks.get("sink_retention_rate"),
            "recent_retention": result.policy_checks.get("recent_retention_rate"),
            "logical_position_valid": bool(result.policy_checks.get("position_plan_valid")),
            "compression_triggered": bool(result.policy_checks.get("compression_triggered")),
            "sink_size": snapshot.get("streaming_state", {}).get("sink_size"),
            "recent_size": snapshot.get("streaming_state", {}).get("recent_size"),
        }
    if policy == H2O_STRICT_CANDIDATE:
        summary_rows = [layer for step in snapshot.get("score_summary_history") or [] for layer in step.get("layers") or []]
        h2o_state = snapshot.get("h2o_state") or {}
        final_heads = list((h2o_state.get("last_step") or {}).get("heads") or [])
        overlap = [len(set(row.get("heavy_positions") or []) & set(row.get("recent_positions") or [])) for row in final_heads]
        output["h2o"] = {
            "attention_score_nonempty": bool(result.policy_checks.get("attention_score_nonempty")),
            "attention_score_finite": bool(result.policy_checks.get("attention_score_finite")),
            "attention_score_nonzero": bool(result.policy_checks.get("attention_score_nonzero")),
            "attention_score_has_variance": bool(result.policy_checks.get("attention_score_has_variance")),
            "score_nonzero_rate": _mean(row.get("nonzero_rate") for row in summary_rows),
            "score_mean": _mean(row.get("score_mean") for row in summary_rows),
            "score_std": _mean(row.get("score_std") for row in summary_rows),
            "score_min": min([float(row.get("score_min")) for row in summary_rows if row.get("score_min") is not None], default=None),
            "score_max": max([float(row.get("score_max")) for row in summary_rows if row.get("score_max") is not None], default=None),
            "per_layer_layout_count": int(result.policy_checks.get("layer_head_layout_count", 0)),
            "per_layer_selection_difference": bool(result.policy_checks.get("per_layer_selection_difference")),
            "per_kv_head_selection_difference": bool(result.policy_checks.get("per_kv_head_selection_difference")),
            "gqa_aggregation": result.policy_checks.get("gqa_aggregation"),
            "heavy_recent_overlap": overlap,
            "selected_positions": final_positions,
            "compression_triggered": bool(result.policy_checks.get("compression_triggered")),
            "zero_score_fallback": False,
            "shared_index_fallback": False,
        }
    return output


def _validate_result(policy: str, result) -> None:
    checks = result.policy_checks
    if policy == STREAMINGLLM_STRICT_CANDIDATE:
        required = ["cache_length_within_budget", "position_plan_valid"]
        if not all(bool(checks.get(name)) for name in required):
            raise StrictLampSanityError(f"StreamingLLM strict invariant failed: {checks}")
        for name in ["sink_retention_rate", "recent_retention_rate"]:
            if checks.get(name) != 1.0:
                raise StrictLampSanityError(f"StreamingLLM retention check failed: {name}={checks.get(name)}")
    if policy == H2O_STRICT_CANDIDATE:
        required = ["cache_length_within_budget", "attention_score_nonempty", "attention_score_finite", "attention_score_nonzero", "attention_score_has_variance", "heavy_selection_not_zero_tie"]
        if not all(bool(checks.get(name)) for name in required):
            raise StrictLampSanityError(f"H2O strict invariant failed: {checks}")


def _trace_path(run_root: str, context: dict, policy: str) -> str:
    token = _sha256(context["sample_key"])[:12]
    return os.path.join(run_root, "traces", context["task"], context["prompt_method"], policy, f"{token}.json")


def _record_from_result(run_root: str, context: dict, result, policy: str, cfg: dict, config_hash: str, manifest_hash: str, generation_hash: str, strict_cfg: dict, strict_full_record: Optional[dict]) -> dict:
    _validate_result(policy, result)
    sample = context["sample"]
    task = context["task"]
    kind = task_type(task)
    raw = result.decoded_text
    parsed, parse_status, parser_error = _parse_prediction_for_record(task, kind, raw, context["candidate_labels"])
    prediction_validity = _prediction_validity_status(task, kind, parsed, parse_status, str(sample.get("target", "")))
    diagnostics = _cache_diagnostics(result, policy)
    full_ids = list(strict_full_record.get("generated_token_ids") or []) if strict_full_record else list(result.generated_token_ids)
    divergence = _first_divergence(full_ids, list(result.generated_token_ids))
    trace_path = _trace_path(run_root, context, policy)
    write_json(trace_path, {
        "task": task, "prompt_method": context["prompt_method"], "policy": policy, "sample_key": context["sample_key"],
        "prompt_token_ids": result.prompt_token_ids, "generated_token_ids": result.generated_token_ids,
        "generation_steps": result.generation_steps, "cache_position_trace": diagnostics.pop("cache_position_trace"),
        "final_cache": {"retained_length": diagnostics["final_cache_length"], "retained_positions": diagnostics["final_retained_positions"], "layer_shapes": result.cache_snapshot.get("layer_shapes")},
        "policy_checks": result.policy_checks, "runtime_stats": result.runtime_stats,
    })
    return {
        "task": task, "split": cfg["split"], "sample_id": str(sample.get("id", sample.get("sample_id", ""))),
        "user_id": str(sample.get("user_id", "")), "sample_key": context["sample_key"], "original_index": context["original_index"],
        "prompt_method": context["prompt_method"], "smoke_role": context.get("smoke_role"), "smoke_selection_rule": context.get("smoke_selection_rule"), "smoke_compression_expected": context.get("smoke_compression_expected"), "policy": policy, "model": cfg["model"]["path"], "backend": "strict_qwen_tokenwise_sdpa",
        "strict_candidate": policy != FULL_KV_STRICT_BACKEND, "formal_strict_registry_name_unlocked": False,
        "config_hash": config_hash, "generation_config_hash": generation_hash, "manifest_hash": manifest_hash, "seed": int(cfg["seed"]),
        "current_query": sample.get("query", ""), "gold": sample.get("target", ""), "candidate_labels": context["candidate_labels"], "allowed_labels": _allowed_labels(task, sample),
        "history_item_count": len(sample.get("profile", []) or []), "raw_prompt": context["raw_prompt"], "rendered_prompt": result.rendered_prompt,
        "prompt_sha256": context["prompt_sha256"], "prompt_token_sha256": _sha256(result.prompt_token_ids), "prompt_token_ids": result.prompt_token_ids,
        "prompt_token_count": len(result.prompt_token_ids), "pre_truncation_token_count": context["pre_truncation_token_count"],
        "post_truncation_token_count": context["post_truncation_token_count"], "truncation_applied": False, "truncation_side": None,
        "removed_token_count": 0, "history_items_removed": 0, "current_query_affected_by_truncation": False,
        "raw_generated_text": raw, "generated_token_ids": result.generated_token_ids, "parsed_prediction": parsed,
        "parse_status": parse_status, "parser_error": parser_error, "prediction_validity_status": prediction_validity, "metric": main_metric(kind), "metric_direction": metric_direction(main_metric(kind)),
        "metric_contribution": _metric_contribution(task, raw, str(sample.get("target", ""))), "generation_stop_reason": "eos_or_max_new_tokens",
        "generated_token_count": len(result.generated_token_ids), "initial_cache_length": diagnostics["initial_cache_length"],
        "final_cache_length": diagnostics["final_cache_length"], "peak_cache_length": diagnostics["peak_cache_length"],
        "eviction_count": diagnostics["eviction_count"], "eviction_step_count": diagnostics["eviction_step_count"], "first_eviction_step": diagnostics["first_eviction_step"],
        "first_divergence_step_relative_to_strict_full": divergence, "generated_token_exact_match_to_strict_full": divergence is None,
        "peak_cuda_allocated_mb": result.runtime_stats.get("peak_cuda_allocated_mb"), "peak_cuda_reserved_mb": result.runtime_stats.get("peak_cuda_reserved_mb"),
        "elapsed_seconds": result.runtime_stats.get("latency_seconds"), "tokens_per_second": result.runtime_stats.get("tokens_per_second"),
        "kv_budget": strict_cfg["kv_budget"], "sink_size": strict_cfg["sink_size"], "recent_size": strict_cfg["recent_size"],
        "heavy_budget": strict_cfg["heavy_budget"], "recent_budget": strict_cfg["recent_budget"], "policy_checks": result.policy_checks,
        "cache_diagnostics": diagnostics, "trace_path": os.path.abspath(trace_path),
        "selected_history_ids": list(context["build"].get("selected_history_ids") or []), "retrieved_history_ids": list(context["build"].get("retrieved_history_ids") or []),
        "frozen_v2_debug_prompt_match": context["frozen_v2_debug_prompt_match"],
        "frozen_sdpa_anchor_role": "diagnostic_only_not_strict_compression_reference", "strict_compression_reference": FULL_KV_STRICT_BACKEND,
        "fallback_to_full_kv": False, "zero_score_fallback": False, "shared_index_fallback": False,
    }


def _artifact_path(run_root: str, context: dict, policy: str) -> str:
    task = context["task"]
    method = context["prompt_method"]
    return os.path.join(run_root, "per_sample", task, f"{method}__{policy}.jsonl")


def _load_existing(path: str, config_hash: str, manifest_hash: str) -> Dict[str, dict]:
    if not os.path.exists(path):
        return {}
    output = {}
    for row in read_jsonl(path):
        key = row.get("sample_key")
        if not key:
            continue
        if row.get("config_hash") != config_hash or row.get("manifest_hash") != manifest_hash:
            raise StrictLampSanityError(f"resume artifact has incompatible config or manifest hash: {path}")
        if key in output:
            raise StrictLampSanityError(f"resume artifact has duplicate sample key: {path}/{key}")
        output[key] = row
    return output


def _load_records_for_check_only(run_root: str, contexts: List[dict], config_hash: str, manifest_hash: str) -> Tuple[List[dict], List[dict]]:
    """Load exactly the immutable Stage C records needed to rebuild one scope."""
    records = []
    for context in contexts:
        for policy in POLICIES:
            path = _artifact_path(run_root, context, policy)
            record = _load_existing(path, config_hash, manifest_hash).get(context["sample_key"])
            if record is None:
                raise StrictLampSanityError(f"check-only artifact is missing a locked record: {path}/{context['sample_key']}")
            records.append(record)
    failures_path = os.path.join(run_root, "failures.jsonl")
    return records, read_jsonl(failures_path) if os.path.exists(failures_path) else []


def _release_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _scope_contexts(
    cfg: dict,
    contexts: List[dict],
    stage: str,
    task_filter: Optional[str] = None,
    prompt_method_filter: Optional[str] = None,
) -> List[dict]:
    if stage == "sanity":
        if (task_filter is None) != (prompt_method_filter is None):
            raise StrictLampSanityError("Stage C shards require both task and prompt-method filters")
        if task_filter is None:
            return contexts
        scoped = [
            context for context in contexts
            if context["task"] == task_filter and context["prompt_method"] == prompt_method_filter
        ]
        expected = int(cfg["max_samples_per_task"])
        if len(scoped) != expected:
            raise StrictLampSanityError(
                "Stage C shard must contain exactly {} locked samples, got {} for {}/{}".format(
                    expected, len(scoped), task_filter, prompt_method_filter
                )
            )
        return scoped
    if stage != "smoke":
        return contexts
    smoke = dict(cfg.get("smoke") or {})
    task = normalize_task(smoke["task"])
    method = str(smoke["prompt_method"])
    index = int(smoke.get("manifest_index", 0))
    budget = int(cfg["strict_backend"]["kv_budget"])
    matching = [context for context in contexts if context["task"] == task and context["prompt_method"] == method]
    base_matches = [context for context in matching if context["manifest_index"] == index]
    if len(base_matches) != 1:
        raise StrictLampSanityError("smoke configuration did not resolve to exactly one manifest sample")
    base = dict(base_matches[0])
    base["smoke_role"] = "base_manifest_sample"
    base["smoke_selection_rule"] = "configured_manifest_index"
    base["smoke_compression_expected"] = int(base["prompt_token_count"] if "prompt_token_count" in base else len(base["prompt_token_ids"])) > budget
    selected = [base]
    if base["smoke_compression_expected"]:
        return selected
    extras = [context for context in matching if context["manifest_index"] > index and len(context["prompt_token_ids"]) > budget]
    if extras:
        extra = dict(extras[0])
        extra["smoke_role"] = "deterministic_eviction_probe"
        extra["smoke_selection_rule"] = "first_later_manifest_sample_with_prompt_tokens_above_kv_budget"
        extra["smoke_compression_expected"] = True
        selected.append(extra)
    return selected


def _run_generation(cfg: dict, run_root: str, contexts: List[dict], backend: StrictQwenGenerationBackend, strict_cfg: dict, config_hash: str, manifest_hash: str, generation_hash: str, resume: bool) -> Tuple[List[dict], List[dict]]:
    records_by_artifact: Dict[str, Dict[str, dict]] = {}
    all_records = []
    failures = []

    def existing_for(context: dict, policy: str) -> Dict[str, dict]:
        path = _artifact_path(run_root, context, policy)
        if path not in records_by_artifact:
            records_by_artifact[path] = _load_existing(path, config_hash, manifest_hash) if resume else {}
        return records_by_artifact[path]

    def persist(context: dict, policy: str) -> None:
        path = _artifact_path(run_root, context, policy)
        rows = list(records_by_artifact[path].values())
        rows.sort(key=lambda row: (int(row.get("original_index", -1)), row.get("sample_key", "")))
        write_jsonl(path, rows)

    for context in contexts:
        full_records = existing_for(context, FULL_KV_STRICT_BACKEND)
        strict_full = full_records.get(context["sample_key"])
        if strict_full is None:
            try:
                result = backend.generate(context["raw_prompt"], FULL_KV_STRICT_BACKEND, kv_budget=strict_cfg["kv_budget"])
                strict_full = _record_from_result(run_root, context, result, FULL_KV_STRICT_BACKEND, cfg, config_hash, manifest_hash, generation_hash, strict_cfg, None)
                full_records[context["sample_key"]] = strict_full
                persist(context, FULL_KV_STRICT_BACKEND)
            except Exception as exc:
                failures.append({"task": context["task"], "prompt_method": context["prompt_method"], "sample_key": context["sample_key"], "policy": FULL_KV_STRICT_BACKEND, "error_type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc()})
                _release_cuda()
                continue
        all_records.append(strict_full)
        _release_cuda()
        for policy in [STREAMINGLLM_STRICT_CANDIDATE, H2O_STRICT_CANDIDATE]:
            policy_records = existing_for(context, policy)
            record = policy_records.get(context["sample_key"])
            if record is None:
                try:
                    kwargs = {"kv_budget": strict_cfg["kv_budget"]}
                    if policy == STREAMINGLLM_STRICT_CANDIDATE:
                        kwargs["sink_size"] = strict_cfg["sink_size"]
                    else:
                        kwargs["heavy_budget"] = strict_cfg["heavy_budget"]
                        kwargs["recent_budget"] = strict_cfg["recent_budget"]
                    result = backend.generate(context["raw_prompt"], policy, **kwargs)
                    record = _record_from_result(run_root, context, result, policy, cfg, config_hash, manifest_hash, generation_hash, strict_cfg, strict_full)
                    policy_records[context["sample_key"]] = record
                    persist(context, policy)
                except Exception as exc:
                    failures.append({"task": context["task"], "prompt_method": context["prompt_method"], "sample_key": context["sample_key"], "policy": policy, "error_type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc()})
                    _release_cuda()
                    continue
            all_records.append(record)
            _release_cuda()
    dedup = {}
    for record in all_records:
        dedup[(record["task"], record["prompt_method"], record["policy"], record["sample_key"])] = record
    return list(dedup.values()), failures


def _frozen_metric_for_scope(reference: dict, task: str, method: str, sample_keys: List[str]) -> Tuple[Optional[float], float]:
    rows = reference["predictions"][(task, method)]
    by_key = {_sample_key(row.get("sample_id", row.get("id", "")), row.get("user_id", "")): row for row in rows}
    selected = [by_key[key] for key in sample_keys if key in by_key]
    alignment = len(selected) / len(sample_keys) if sample_keys else 0.0
    if not selected:
        return None, alignment
    values = fullkv_base._score(task, task_type(task), [str(row.get("prediction", "")) for row in selected], [str(row.get("target", row.get("gold", ""))) for row in selected])
    score = values.get(main_metric(task_type(task)))
    return None if score is None else float(score), alignment


def _summarize(cfg: dict, contexts: List[dict], records: List[dict], failures: List[dict], reference: dict) -> Tuple[List[dict], List[dict], List[dict]]:
    record_map = {(row["task"], row["prompt_method"], row["policy"], row["sample_key"]): row for row in records}
    contexts_by_combo = defaultdict(list)
    for context in contexts:
        contexts_by_combo[(context["task"], context["prompt_method"])].append(context)
    failures_by_combo = defaultdict(int)
    for failure in failures:
        failures_by_combo[(failure.get("task"), failure.get("prompt_method"), failure.get("policy"))] += 1

    aggregate = []
    backend_delta = []
    compression = []
    for (task, method), combo_contexts in sorted(contexts_by_combo.items()):
        sample_keys = [context["sample_key"] for context in combo_contexts]
        frozen_score, alignment_rate = _frozen_metric_for_scope(reference, task, method, sample_keys)
        full_by_key = {key: record_map.get((task, method, FULL_KV_STRICT_BACKEND, key)) for key in sample_keys}
        strict_full_score = None
        combo_rows = []
        for policy in POLICIES:
            combo_records = [record_map[(task, method, policy, key)] for key in sample_keys if (task, method, policy, key) in record_map]
            values = fullkv_base._score(task, task_type(task), [str(row["raw_generated_text"]) for row in combo_records], [str(row["gold"]) for row in combo_records]) if combo_records else {}
            metric = main_metric(task_type(task))
            score = values.get(metric)
            score = None if score is None else float(score)
            if policy == FULL_KV_STRICT_BACKEND:
                strict_full_score = score
            row = {
                "task": task, "prompt_method": method, "policy": policy, "metric": metric, "metric_direction": metric_direction(metric), "score": score,
                "planned_sample_count": len(sample_keys), "completed_sample_count": len(combo_records),
                "valid_sample_count": sum(item.get("prediction_validity_status") not in {"parser_failure", "parsed_but_invalid_prediction"} for item in combo_records),
                "expected_sample_count": len(sample_keys),
                "parser_failure_count": sum(item.get("prediction_validity_status") == "parser_failure" for item in combo_records),
                "parse_failure_count": sum(item.get("prediction_validity_status") == "parser_failure" for item in combo_records),
                "invalid_prediction_count": sum(item.get("prediction_validity_status") == "parsed_but_invalid_prediction" for item in combo_records),
                "valid_but_incorrect_prediction_count": sum(item.get("prediction_validity_status") == "valid_but_incorrect_prediction" for item in combo_records),
                "valid_and_correct_prediction_count": sum(item.get("prediction_validity_status") == "valid_and_correct_prediction" for item in combo_records),
                "exact_prediction_match_to_strict_full": _mean(int(item["parsed_prediction"] == (full_by_key.get(item["sample_key"]) or {}).get("parsed_prediction")) for item in combo_records),
                "generated_token_exact_match_to_strict_full": _mean(int(bool(item["generated_token_exact_match_to_strict_full"])) for item in combo_records),
                "first_divergence_sample_count": sum(item["first_divergence_step_relative_to_strict_full"] is not None for item in combo_records),
                "total_eviction_count": sum(int(item["eviction_count"]) for item in combo_records), "total_eviction_step_count": sum(int(item["eviction_step_count"]) for item in combo_records),
                "samples_with_eviction": sum(int(item["eviction_count"]) > 0 for item in combo_records), "samples_with_multiple_evictions": sum(int(item["eviction_step_count"]) > 1 for item in combo_records),
                "avg_prompt_tokens": _mean(item["prompt_token_count"] for item in combo_records), "avg_generated_tokens": _mean(item["generated_token_count"] for item in combo_records),
                "peak_cuda_allocated_mb": _max(item["peak_cuda_allocated_mb"] for item in combo_records), "peak_cuda_reserved_mb": _max(item["peak_cuda_reserved_mb"] for item in combo_records),
                "avg_runtime_seconds": _mean(item["elapsed_seconds"] for item in combo_records), "avg_tokens_per_second": _mean(item["tokens_per_second"] for item in combo_records),
                "failure_count": failures_by_combo[(task, method, policy)], "frozen_sdpa_anchor_score": frozen_score, "strict_full_score": None,
                "backend_delta_strict_full_minus_frozen_sdpa": None, "sample_alignment_rate": alignment_rate, "compression_delta": None,
                "compression_reference": FULL_KV_STRICT_BACKEND, "frozen_anchor_note": "diagnostic only; frozen SDPA is not the strict compression reference",
            }
            aggregate.append(row)
            combo_rows.append(row)
        for row in combo_rows:
            row["strict_full_score"] = strict_full_score
            if strict_full_score is not None and frozen_score is not None:
                row["backend_delta_strict_full_minus_frozen_sdpa"] = round(strict_full_score - frozen_score, 6)
            if row["score"] is not None and strict_full_score is not None:
                if row["policy"] == FULL_KV_STRICT_BACKEND:
                    row["compression_delta"] = 0.0
                elif row["metric_direction"] == "lower_is_better":
                    row["compression_delta"] = round(strict_full_score - row["score"], 6)
                else:
                    row["compression_delta"] = round(row["score"] - strict_full_score, 6)
            if row["policy"] == FULL_KV_STRICT_BACKEND:
                backend_delta.append({"task": task, "prompt_method": method, "metric": row["metric"], "frozen_sdpa_anchor_score": frozen_score, "strict_full_score": strict_full_score, "backend_delta_strict_full_minus_frozen_sdpa": row["backend_delta_strict_full_minus_frozen_sdpa"], "sample_alignment_rate": alignment_rate, "note": "Diagnostic only. Do not use this delta as strict compression delta."})
            elif row["policy"] in {STREAMINGLLM_STRICT_CANDIDATE, H2O_STRICT_CANDIDATE}:
                compression.append({"task": task, "prompt_method": method, "metric": row["metric"], "metric_direction": row["metric_direction"], "policy": row["policy"], "strict_full_score": strict_full_score, "compressed_score": row["score"], "compression_delta": row["compression_delta"], "interpretation": "positive=compressed_better_zero=no_change_negative=compressed_worse", "reference": FULL_KV_STRICT_BACKEND})
    return aggregate, backend_delta, compression


def _check_end_to_end(
    stage: str,
    contexts: List[dict],
    records: List[dict],
    failures: List[dict],
    aggregate: List[dict],
    manifest_hash: Optional[str] = None,
) -> dict:
    checks = []
    def add(name: str, passed: bool, note: str = "") -> None:
        checks.append({"name": name, "status": "PASS" if passed else "FAIL", "note": note})

    record_map = {(row["task"], row["prompt_method"], row["policy"], row["sample_key"]): row for row in records}
    expected_by_combo = defaultdict(list)
    for context in contexts:
        expected_by_combo[(context["task"], context["prompt_method"])].append(context)
    add("no_generation_failures", not failures, f"count={len(failures)}")
    add("formal_registry_names_locked", all(not bool(row.get("formal_strict_registry_name_unlocked")) for row in records))
    add("strict_full_backend_only", all(row.get("backend") == "strict_qwen_tokenwise_sdpa" for row in records))
    add("no_silent_fallback", all(not bool(row.get("fallback_to_full_kv")) and not bool(row.get("zero_score_fallback")) and not bool(row.get("shared_index_fallback")) for row in records))
    add("no_frozen_sdpa_direct_compression_reference", all(row.get("strict_compression_reference") == FULL_KV_STRICT_BACKEND for row in records))
    add("manifest_hash_aligned", bool(records) and (manifest_hash is None or all(row.get("manifest_hash") == manifest_hash for row in records)))
    add("no_oom", not any("out of memory" in str(item.get("error", "")).lower() for item in failures))
    add("failure_context_preserved", all(item.get("task") and item.get("prompt_method") and item.get("sample_key") and item.get("policy") and item.get("traceback") for item in failures))

    all_prompt_aligned = True
    all_token_aligned = True
    all_samples_aligned = True
    all_generation_aligned = True
    for (task, method), combo_contexts in expected_by_combo.items():
        expected_keys = [context["sample_key"] for context in combo_contexts]
        policy_rows = {}
        for policy in POLICIES:
            rows = [record_map.get((task, method, policy, key)) for key in expected_keys]
            rows = [row for row in rows if row is not None]
            policy_rows[policy] = rows
            if [row["sample_key"] for row in rows] != expected_keys:
                all_samples_aligned = False
        if all(len(policy_rows[policy]) == len(expected_keys) for policy in POLICIES):
            for index in range(len(expected_keys)):
                rows = [policy_rows[policy][index] for policy in POLICIES]
                if len({row["raw_prompt"] for row in rows}) != 1 or len({row["prompt_sha256"] for row in rows}) != 1:
                    all_prompt_aligned = False
                if len({tuple(row["prompt_token_ids"]) for row in rows}) != 1:
                    all_token_aligned = False
                if len({row["generation_config_hash"] for row in rows}) != 1:
                    all_generation_aligned = False
    add("policy_sample_ids_aligned", all_samples_aligned)
    add("policy_raw_prompts_aligned", all_prompt_aligned)
    add("policy_prompt_token_ids_aligned", all_token_aligned)
    add("policy_generation_config_aligned", all_generation_aligned)

    streams = [row for row in records if row["policy"] == STREAMINGLLM_STRICT_CANDIDATE]
    h2os = [row for row in records if row["policy"] == H2O_STRICT_CANDIDATE]
    add("streaming_sink_and_recent_retained", bool(streams) and all(row["cache_diagnostics"].get("streamingllm", {}).get("sink_retention") == 1.0 and row["cache_diagnostics"].get("streamingllm", {}).get("recent_retention") == 1.0 and bool(row["cache_diagnostics"].get("streamingllm", {}).get("logical_position_valid")) and bool(row["cache_diagnostics"].get("budget_check")) for row in streams))
    add("h2o_scores_valid", bool(h2os) and all(bool(row["cache_diagnostics"].get("h2o", {}).get("attention_score_nonempty")) and bool(row["cache_diagnostics"].get("h2o", {}).get("attention_score_finite")) and bool(row["cache_diagnostics"].get("h2o", {}).get("attention_score_nonzero")) and bool(row["cache_diagnostics"].get("h2o", {}).get("attention_score_has_variance")) and bool(row["cache_diagnostics"].get("budget_check")) for row in h2os))
    add("h2o_no_zero_or_shared_fallback", bool(h2os) and all(not bool(row["cache_diagnostics"].get("h2o", {}).get("zero_score_fallback")) and not bool(row["cache_diagnostics"].get("h2o", {}).get("shared_index_fallback")) for row in h2os))
    add("h2o_no_zero_score_fallback", bool(h2os) and all(not bool(row["cache_diagnostics"].get("h2o", {}).get("zero_score_fallback")) for row in h2os))
    add("h2o_no_shared_index_fallback", bool(h2os) and all(not bool(row["cache_diagnostics"].get("h2o", {}).get("shared_index_fallback")) for row in h2os))
    compressed_rows = streams + h2os
    add("no_compressed_cache_overflow", bool(compressed_rows) and all(bool(row["cache_diagnostics"].get("budget_check")) and int(row["final_cache_length"]) <= int(row["kv_budget"]) for row in compressed_rows))
    add("streaming_position_invariants", bool(streams) and all(bool(row["cache_diagnostics"].get("streamingllm", {}).get("logical_position_valid")) for row in streams))
    add("metric_direction_lamp3_mae", all(row.get("metric") != "mae" or row.get("metric_direction") == "lower_is_better" for row in records))
    add("no_nan_inf_or_cache_exception", not failures)
    add("aggregate_has_records", bool(aggregate))
    aggregate_reconstructable = True
    unavailable_metric_rows = []
    for aggregate_row in aggregate:
        aggregate_task = aggregate_row["task"]
        aggregate_method = aggregate_row["prompt_method"]
        aggregate_policy = aggregate_row["policy"]
        source_rows = [row for row in records if row["task"] == aggregate_task and row["prompt_method"] == aggregate_method and row["policy"] == aggregate_policy]
        if not source_rows:
            aggregate_reconstructable = False
            continue
        reconstructed = fullkv_base._score(aggregate_task, task_type(aggregate_task), [str(row["raw_generated_text"]) for row in source_rows], [str(row["gold"]) for row in source_rows]).get(aggregate_row["metric"])
        expected_score = aggregate_row.get("score")
        if not _metric_scores_equivalent(expected_score, reconstructed):
            aggregate_reconstructable = False
        elif expected_score is None:
            unavailable_metric_rows.append(f"{aggregate_task}/{aggregate_method}/{aggregate_policy}")
    add("aggregate_reconstructable_from_per_sample", aggregate_reconstructable)
    if unavailable_metric_rows:
        checks.append({
            "name": "aggregate_metric_unavailable_due_to_invalid_predictions",
            "status": "WARN",
            "note": ", ".join(unavailable_metric_rows),
        })
    add("per_sample_records_complete", len(records) == len(contexts) * len(POLICIES))
    if stage == "smoke":
        smoke_rows = list(records)
        add("smoke_task_and_local_label_space", bool(smoke_rows) and all(row["task"] == "LaMP-2" and str(row["gold"]).strip().lower() in LAMP2_CATEGORIES for row in smoke_rows))
        parser_success = bool(smoke_rows) and all(_parser_execution_succeeded(row) for row in smoke_rows)
        add("smoke_prediction_parser_success", parser_success)
        unrecognized = [row for row in smoke_rows if str(row.get("parse_status", "")).startswith("unrecognized_")]
        if unrecognized:
            details = ", ".join("{}:{}".format(row.get("policy"), row.get("parse_status")) for row in unrecognized)
            checks.append({"name": "smoke_unrecognized_model_labels", "status": "WARN", "note": "count={}; {}".format(len(unrecognized), details)})
        add("smoke_metric_contributions_available", bool(smoke_rows) and all(row.get("metric_contribution") is not None for row in smoke_rows))
        smoke_compressed = streams + h2os
        add("smoke_compression_observed", bool(smoke_compressed) and any(int(row["eviction_count"]) > 0 for row in smoke_compressed))
        base_rows = [row for row in smoke_rows if row.get("smoke_role") == "base_manifest_sample"]
        add("smoke_base_manifest_sample_retained", len(base_rows) == len(POLICIES))
        triggered_h2o = [row for row in h2os if int(row["eviction_count"]) > 0]
        add("smoke_h2o_layout_diversity", bool(triggered_h2o) and any(bool(row["cache_diagnostics"].get("h2o", {}).get("per_layer_selection_difference")) or bool(row["cache_diagnostics"].get("h2o", {}).get("per_kv_head_selection_difference")) for row in triggered_h2o))
    if stage == "sanity":
        parser_failures = [row for row in records if row.get("prediction_validity_status") == "parser_failure"]
        invalid_predictions = [row for row in records if row.get("prediction_validity_status") == "parsed_but_invalid_prediction"]
        add("no_parser_failures", not parser_failures, "count={}".format(len(parser_failures)))
        if invalid_predictions:
            details = ", ".join("{}:{}/{}".format(row.get("policy"), row.get("task"), row.get("sample_id")) for row in invalid_predictions[:20])
            checks.append({"name": "parsed_but_invalid_predictions", "status": "WARN", "note": "count={}; {}".format(len(invalid_predictions), details)})
        compressed = streams + h2os
        add("compression_triggered_for_some_samples", any(int(row["eviction_count"]) > 0 for row in compressed))
        add("multi_eviction_for_some_samples", any(int(row["eviction_step_count"]) > 1 for row in compressed))
        triggered_h2o = [row for row in h2os if int(row["eviction_count"]) > 0]
        add("h2o_nonshared_layout_observed", bool(triggered_h2o) and any(bool(row["cache_diagnostics"].get("h2o", {}).get("per_layer_selection_difference")) or bool(row["cache_diagnostics"].get("h2o", {}).get("per_kv_head_selection_difference")) for row in triggered_h2o))
    status = "PASS" if all(check["status"] != "FAIL" for check in checks) else "FAIL"
    return {"status": status, "stage": stage, "checks": checks, "failed_items": [check for check in checks if check["status"] == "FAIL"], "warning_items": [check for check in checks if check["status"] == "WARN"]}


def _write_markdown(path: str, stage: str, readiness_state: str, aggregate: List[dict], check: dict) -> None:
    check_status = check["status"]
    lines = [
        "# Strict KV 10-sample LaMP Sanity",
        "",
        f"- Stage: **{stage}**",
        f"- Status: **{check_status}**",
        f"- Readiness: **{readiness_state}**",
        "- Direct strict compression reference: `full_kv_strict_backend`.",
        "- Frozen v2 SDPA values are diagnostic anchors only and are never used as strict compression deltas.",
        "- Formal `strict_streamingllm` and `strict_h2o` registry names remain locked.",
        "",
        "| Task | Method | Policy | Metric | Score | Strict Full | Compression Delta | Valid Samples | Failures |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate:
        def fmt(value):
            return "" if value is None else f"{float(value):.6f}"
        task = row["task"]
        method = row["prompt_method"]
        policy = row["policy"]
        metric = row["metric"]
        score = fmt(row["score"])
        strict_full = fmt(row["strict_full_score"])
        compression_delta = fmt(row["compression_delta"])
        valid_samples = row["valid_sample_count"]
        failure_count = row["failure_count"]
        lines.append(f"| {task} | {method} | {policy} | {metric} | {score} | {strict_full} | {compression_delta} | {valid_samples} | {failure_count} |")
    lines.extend(["", "## Checks", ""])
    for item in check.get("checks", []):
        name = item["name"]
        item_status = item["status"]
        note_value = item.get("note")
        note = f": {note_value}" if note_value else ""
        lines.append(f"- {item_status} `{name}`{note}")
    lines.extend(["", "This sanity validates the end-to-end path only. It does not establish paper-final strict reproduction or method performance.", ""])
    _write_text(path, "\n".join(lines))


def _write_common_artifacts(run_root: str, cfg: dict, manifest: dict, manifest_hash: str, dry_run: dict) -> None:
    _write_yaml(os.path.join(run_root, "config_resolved.yaml"), cfg)
    write_json(os.path.join(run_root, "sample_manifest.json"), manifest)
    _write_text(os.path.join(run_root, "sample_manifest_hash.txt"), manifest_hash + "\n")
    write_json(os.path.join(run_root, "dry_run_report.json"), dry_run)
    write_json(os.path.join(run_root, "slurm", "slurm_context.json"), {"slurm_job_id": os.environ.get("SLURM_JOB_ID"), "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"), "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"), "submit_dir": os.environ.get("SLURM_SUBMIT_DIR")})


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = read_yaml(args.config)
    run_id = args.run_id or timestamp_id()
    output_root = cfg["output_root"]
    run_root = _abs_path(args.output_dir or f"{output_root}_{run_id}")
    ensure_dir(run_root)
    failures: List[dict] = []
    config_hash = _sha256(cfg)
    readiness_state = "NOT_STARTED"
    try:
        if list(cfg.get("policies") or []) != POLICIES:
            raise StrictLampSanityError("strict 10-sample LaMP sanity must use exactly the three candidate policies")
        if list(cfg.get("prompt_methods") or []) != PROMPT_METHODS:
            raise StrictLampSanityError("strict 10-sample LaMP sanity prompt methods must be no_profile, rag, proper_style_pag")
        if any(normalize_task(task) not in TASKS for task in cfg.get("tasks") or []):
            raise StrictLampSanityError("configured task is outside the frozen v2 task set")
        if int(cfg["max_samples_per_task"]) != 10:
            raise StrictLampSanityError("this stage must remain max_samples_per_task=10")
        if args.preflight_only and args.stage != "sanity":
            raise StrictLampSanityError("preflight-only is reserved for Stage C sanity")
        if args.check_only and (args.stage != "sanity" or args.preflight_only or not args.output_dir):
            raise StrictLampSanityError("check-only is reserved for an existing Stage C sanity shard output directory")
        if args.stage != "sanity" and (args.task_filter or args.prompt_method_filter):
            raise StrictLampSanityError("task and prompt-method filters are reserved for Stage C sanity shards")
        if args.stage == "sanity" and args.resume:
            raise StrictLampSanityError("Stage C must not resume or mix prior Stage A/B outputs")
        set_seed(int(cfg["seed"]))
        strict_cfg = _policy_config(cfg)
        generation_cfg = _generation_config(cfg)
        generation_hash = _sha256(generation_cfg)
        micro = _micro_readiness(cfg)
        reference = frozen_pilot._load_reference(cfg["frozen_v2_reference_root"], [normalize_task(task) for task in cfg["tasks"]], int(cfg.get("frozen_reference_sample_count", 500)))
        manifest, selected_by_task, manifest_path, manifest_hash = _load_or_create_manifest(cfg, reference, args.stage)
        stage_c_preflight = None
        if args.check_only:
            prior_preflight_path = os.path.join(run_root, "stage_c_preflight.json")
            stage_c_preflight = read_json(prior_preflight_path) if os.path.exists(prior_preflight_path) else {}
            if stage_c_preflight.get("status") != "PASS" or stage_c_preflight.get("manifest_hash") != manifest_hash:
                raise StrictLampSanityError("check-only requires a passing Stage C preflight with the current manifest hash")
        if args.stage == "sanity" and not args.check_only:
            stage_c_preflight = _stage_c_static_preflight(
                cfg,
                manifest,
                manifest_hash,
                args.target_output_dir or run_root,
                args.task_filter,
                args.prompt_method_filter,
                require_new_output=bool(args.preflight_only),
            )
            write_json(os.path.join(run_root, "stage_c_preflight.json"), stage_c_preflight)
            if stage_c_preflight["status"] != "PASS":
                readiness_state = "PREFLIGHT_FAILED"
                _write_yaml(os.path.join(run_root, "config_resolved.yaml"), cfg)
                write_json(os.path.join(run_root, "sample_manifest.json"), manifest)
                _write_text(os.path.join(run_root, "sample_manifest_hash.txt"), manifest_hash + "\n")
                write_json(os.path.join(run_root, "readiness.json"), {"state": readiness_state, "formal_strict_names_unlocked": False, "strict_reproduction_ready": False, "preflight_passed": False})
                write_json(os.path.join(run_root, "run_manifest.json"), {"status": "PREFLIGHT_FAILED", "stage": args.stage, "run_id": run_id, "output_dir": run_root, "config_hash": config_hash, "sample_manifest_path": manifest_path, "sample_manifest_hash": manifest_hash, "stage_c_preflight": stage_c_preflight, "formal_strict_names_unlocked": False, "strict_reproduction_ready": False})
                print("status=PREFLIGHT_FAILED output_dir={}".format(run_root), file=sys.stderr)
                return 1
            if args.preflight_only:
                _write_yaml(os.path.join(run_root, "config_resolved.yaml"), cfg)
                write_json(os.path.join(run_root, "sample_manifest.json"), manifest)
                _write_text(os.path.join(run_root, "sample_manifest_hash.txt"), manifest_hash + "\n")
                write_json(os.path.join(run_root, "readiness.json"), {"state": "STAGE_C_SUBMITTED", "formal_strict_names_unlocked": False, "strict_reproduction_ready": False, "preflight_passed": True})
                write_json(os.path.join(run_root, "run_manifest.json"), {"status": "PREFLIGHT_PASS", "state": "STAGE_C_SUBMITTED", "stage": args.stage, "run_id": run_id, "output_dir": run_root, "config_hash": config_hash, "sample_manifest_path": manifest_path, "sample_manifest_hash": manifest_hash, "stage_c_preflight": stage_c_preflight, "formal_strict_names_unlocked": False, "strict_reproduction_ready": False})
                print("status=PREFLIGHT_PASS state=STAGE_C_SUBMITTED output_dir={}".format(run_root))
                return 0

        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["path"], local_files_only=True, trust_remote_code=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        contexts, profile_checks, prompt_failures = _build_prompt_contexts(cfg, reference, selected_by_task, tokenizer)
        dry_run = _dry_run_report(cfg, contexts, prompt_failures, manifest_hash, config_hash)
        dry_run["micro_readiness"] = micro
        dry_run["profile_cache_checks"] = profile_checks
        dry_run["manifest_path"] = manifest_path
        if not args.check_only:
            _write_common_artifacts(run_root, cfg, manifest, manifest_hash, dry_run)
        if dry_run["status"] != "PASS":
            readiness_state = "DRY_RUN_FAILED"
            check = {"status": "FAIL", "stage": args.stage, "checks": [], "failed_items": prompt_failures}
            write_json(os.path.join(run_root, "readiness.json"), {"state": readiness_state, "formal_strict_names_unlocked": False, "strict_reproduction_ready": False, "dry_run_passed": False})
            write_jsonl(os.path.join(run_root, "failures.jsonl"), [{"stage": "dry-run", "error": item} for item in prompt_failures])
            _write_markdown(os.path.join(run_root, "strict_kv_lamp_10sample.md"), args.stage, readiness_state, [], check)
            return 1
        if args.stage == "dry-run":
            readiness_state = StrictReadinessState.READY_FOR_10SAMPLE_LAMP_SANITY.value
            check = {"status": "PASS", "stage": "dry-run", "checks": [{"name": "dry_run_validation", "status": "PASS", "note": "model was not loaded"}], "failed_items": []}
            write_json(os.path.join(run_root, "strict_kv_lamp_10sample_check.json"), check)
            write_json(os.path.join(run_root, "readiness.json"), {"state": readiness_state, "formal_strict_names_unlocked": False, "strict_reproduction_ready": False, "dry_run_passed": True, "smoke_passed": None, "lamp_10sample_sanity_passed": None, "legacy_readiness_alias": "READY_FOR_LAMP10"})
            _write_markdown(os.path.join(run_root, "strict_kv_lamp_10sample.md"), args.stage, readiness_state, [], check)
            write_json(os.path.join(run_root, "run_manifest.json"), {"status": "DRY_RUN_PASS", "stage": args.stage, "run_id": run_id, "output_dir": run_root, "config_path": _abs_path(args.config), "config_hash": config_hash, "sample_manifest_path": manifest_path, "sample_manifest_hash": manifest_hash, "frozen_v2_reference_root": reference["root"], "strict_full_reference": FULL_KV_STRICT_BACKEND, "formal_strict_names_unlocked": False})
            print(f"status=DRY_RUN_PASS output_dir={run_root}")
            return 0

        scoped_contexts = _scope_contexts(cfg, contexts, args.stage, args.task_filter, args.prompt_method_filter)
        if args.check_only:
            records, failures = _load_records_for_check_only(run_root, scoped_contexts, config_hash, manifest_hash)
        else:
            model, runtime_tokenizer = _load_strict_model(cfg)
            if runtime_tokenizer.get_vocab() != tokenizer.get_vocab():
                raise StrictLampSanityError("dry-run tokenizer differs from strict generation tokenizer")
            backend = StrictQwenGenerationBackend(model, runtime_tokenizer, max_new_tokens=generation_cfg["max_new_tokens"], top_k=generation_cfg["top_k_logits"])
            records, failures = _run_generation(cfg, run_root, scoped_contexts, backend, strict_cfg, config_hash, manifest_hash, generation_hash, args.resume)
        write_jsonl(os.path.join(run_root, "failures.jsonl"), failures)
        aggregate, backend_delta, compression = _summarize(cfg, scoped_contexts, records, failures, reference)
        write_csv(os.path.join(run_root, "aggregate_results.csv"), aggregate, list(aggregate[0].keys()) if aggregate else ["task"])
        write_json(os.path.join(run_root, "aggregate_results.json"), aggregate)
        write_csv(os.path.join(run_root, "backend_delta_report.csv"), backend_delta, list(backend_delta[0].keys()) if backend_delta else ["task"])
        write_csv(os.path.join(run_root, "compression_delta_report.csv"), compression, list(compression[0].keys()) if compression else ["task"])
        check = _check_end_to_end(args.stage, scoped_contexts, records, failures, aggregate, manifest_hash)
        smoke_status = None
        if args.stage == "smoke":
            smoke_status = "SMOKE_PASS" if check["status"] == "PASS" else "SMOKE_FAILED"
            smoke_scopes = [
                {
                    "task": context["task"],
                    "prompt_method": context["prompt_method"],
                    "sample_id": context["sample"].get("id", context["sample"].get("sample_id")),
                    "sample_key": context["sample_key"],
                    "manifest_index": context["manifest_index"],
                    "selection_role": context.get("smoke_role"),
                    "selection_rule": context.get("smoke_selection_rule"),
                    "compression_expected": context.get("smoke_compression_expected"),
                }
                for context in scoped_contexts
            ]
            write_json(os.path.join(run_root, "smoke_report.json"), {
                "status": smoke_status,
                "scopes": smoke_scopes,
                "policies": POLICIES,
                "records": records,
                "aggregate": aggregate,
                "check": check,
                "failures": failures,
            })
        write_json(os.path.join(run_root, "strict_kv_lamp_10sample_check.json"), check)
        if check["status"] != "PASS":
            readiness_state = StrictReadinessState.SMOKE_FAILED.value if args.stage == "smoke" else "STAGE_C_SANITY_FAILED"
        elif args.stage == "smoke":
            readiness_state = StrictReadinessState.SMOKE_PASS.value
        else:
            readiness_state = "READY_FOR_STRICT_REPRODUCTION_AUDIT"
        write_json(os.path.join(run_root, "readiness.json"), {"state": readiness_state, "formal_strict_names_unlocked": False, "strict_reproduction_ready": False, "dry_run_passed": True, "smoke_passed": check["status"] == "PASS" if args.stage == "smoke" else None, "smoke_status": smoke_status, "lamp_10sample_sanity_passed": check["status"] == "PASS" if args.stage == "sanity" else None, "strict_full_reference": FULL_KV_STRICT_BACKEND})
        _write_markdown(os.path.join(run_root, "strict_kv_lamp_10sample.md"), args.stage, readiness_state, aggregate, check)
        write_json(os.path.join(run_root, "run_manifest.json"), {"status": smoke_status if args.stage == "smoke" else ("PASS" if check["status"] == "PASS" else "FAIL"), "stage": args.stage, "run_id": run_id, "output_dir": run_root, "config_path": _abs_path(args.config), "config_hash": config_hash, "sample_manifest_path": manifest_path, "sample_manifest_hash": manifest_hash, "frozen_v2_reference_root": reference["root"], "strict_full_reference": FULL_KV_STRICT_BACKEND, "frozen_sdpa_anchor_role": "diagnostic_only_not_strict_compression_reference", "policy_list": POLICIES, "prompt_method_list": cfg["prompt_methods"], "task_list": cfg["tasks"], "formal_strict_names_unlocked": False, "strict_reproduction_ready": False, "readiness_state": readiness_state, "stage_c_preflight": stage_c_preflight, "shard": {"task_filter": args.task_filter, "prompt_method_filter": args.prompt_method_filter, "planned_contexts": len(scoped_contexts)}, "output_paths": {"aggregate_results": os.path.join(run_root, "aggregate_results.csv"), "backend_delta": os.path.join(run_root, "backend_delta_report.csv"), "compression_delta": os.path.join(run_root, "compression_delta_report.csv"), "check": os.path.join(run_root, "strict_kv_lamp_10sample_check.json")}})
        final_status = check["status"]
        print(f"status={final_status} readiness={readiness_state} output_dir={run_root}")
        return 0 if check["status"] == "PASS" else 1
    except Exception as exc:
        readiness_state = ("STAGE_C_RUN_FAILED" if args.stage == "sanity" else "RUN_FAILED") if readiness_state != "DRY_RUN_FAILED" else readiness_state
        failure = {"stage": args.stage, "error_type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc()}
        write_jsonl(os.path.join(run_root, "failures.jsonl"), failures + [failure])
        write_json(os.path.join(run_root, "readiness.json"), {"state": readiness_state, "formal_strict_names_unlocked": False, "strict_reproduction_ready": False})
        write_json(os.path.join(run_root, "run_manifest.json"), {"status": "FAIL", "stage": args.stage, "run_id": run_id, "output_dir": run_root, "config_path": _abs_path(args.config), "failure": failure, "formal_strict_names_unlocked": False})
        print(f"status=FAIL stage={args.stage} output_dir={run_root}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

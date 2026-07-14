"""Run the frozen-v2-aligned KV robustness pilot.

This runner deliberately reuses the v2 prompt builders and existing profile
caches. It only switches the cache policy at generation time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import traceback
from datetime import datetime
from statistics import mean
from typing import Dict, Iterable, List, Optional, Tuple

from scripts import run_proper_prompt_baselines_fullkv_main_v2 as v2
from scripts import run_proper_prompt_baselines_fullkv_sanity as fullkv_base
from src.data.lamp_loader import load_lamp_samples, normalize_task, task_type
from src.evaluation.metrics import main_metric, metric_direction, parse_prediction
from src.kv.full_kv import FullKVPolicy
from src.kv.h2o import H2OPolicy
from src.kv.streamingllm import StreamingLLMPolicy
from src.models.hf_lm_wrapper import HFLMWrapper
from src.prompt_baselines.debug_utils import apply_debug_summary, kv_retention_row
from src.prompt_baselines.profile_generation import load_cached_profiles
from src.prompt_baselines.prompt_baseline_registry import build_prompt, resolve_prompt_method
from src.prompt_baselines.prompt_templates import clean_text, task_instruction
from src.utils.io import ensure_dir, read_json, read_jsonl, read_yaml, timestamp_id, write_csv, write_json, write_jsonl
from src.utils.logging import Logger
from src.utils.seed import set_seed


REQUIRED_TASKS = list(v2.REQUIRED_TASKS)
REQUIRED_METHODS = list(v2.REQUIRED_METHODS)
REQUIRED_POLICIES = ["full_kv", "streamingllm_approx", "h2o_shared"]

POLICY_NOTES = {
    "full_kv": "Unbounded full-KV pilot rerun used only to validate the frozen v2 reference alignment.",
    "streamingllm_approx": (
        "streamingllm_approx is a StreamingLLM-style approximation based on attention sinks plus recent tokens "
        "under HuggingFace KV pruning. It is not a strict reproduction of StreamingLLM because it does not "
        "implement pre-RoPE key cache or rolling positional re-indexing."
    ),
    "h2o_shared": (
        "h2o_shared is an H2O-style shared heavy-hitter KV policy. It uses cross-layer shared keep indices and "
        "other approximations, so it is reported as h2o_shared / H2O-style shared policy rather than strict H2O."
    ),
}

METHOD_DEFINITIONS = {
    "no_profile": "Current task input and instruction only; no user history or profile.",
    "icl_recent": "Recent user history as in-context examples.",
    "rag": "Query-relevant BM25 user history without a generated profile.",
    "majority_profile_pag": "Weak majority-prior profile ablation retained from the old PAG implementation.",
    "proper_style_pag": "Rich LLM-generated profile plus top-1 BM25 retrieved history and current task.",
}

RAW_METRIC_FIELDS = [
    "task", "prompt_method", "kv_policy", "kv_method", "main_metric", "metric_direction", "main_score",
    "accuracy", "macro_f1", "rouge_1", "rouge_l", "mae", "rmse", "personalization_gain",
    "full_kv_reference_score", "pilot_full_kv_score", "full_kv_reproduction_delta", "full_kv_alignment_status",
    "compression_drop", "relative_drop", "needs_manual_inspection", "kv_budget", "configured_kv_budget",
    "effective_kv_budget", "sink_size", "recent_size", "effective_recent_size", "heavy_ratio", "recent_ratio",
    "avg_prompt_tokens", "avg_profile_tokens", "avg_history_tokens", "avg_retrieved_items",
    "avg_original_prompt_kv_len", "avg_retained_kv_len", "compression_ratio", "compression_triggered",
    "compression_status", "debug_required", "h2o_shared_eager_comparability", "avg_compression_ratio", "avg_retention_drop_tokens",
    "instruction_tail_check_pass_rate", "query_tail_check_pass_rate", "tail_retention_pass_rate",
    "sink_retention_pass_rate", "recent_retention_pass_rate",
    "compression_trigger_rate", "kv_memory_note", "latency", "tokens_per_second", "peak_memory",
    "full_kv_prediction_match_rate", "run_id", "output_dir", "notes",
]

ROBUSTNESS_TABLE_FIELDS = [
    "Task", "Metric", "Method", "KV Policy", "Score", "FullKV Reference Score", "Pilot FullKV Score",
    "FullKV Reproduction Delta", "Compression Drop", "Relative Drop", "Needs Manual Inspection", "KV Budget",
    "Compression Status", "Notes",
]

DROP_TABLE_FIELDS = [
    "Task", "Metric", "Method", "KV Policy", "Score", "FullKV Reference Score", "Compression Drop",
    "Relative Drop", "Needs Manual Inspection", "Compression Status", "KV Budget", "Notes",
]

METHOD_SUMMARY_FIELDS = [
    "Method", "Avg Compression Drop", "Avg Relative Drop", "Worst Task", "Worst Policy",
    "Best Robustness Policy", "Needs Manual Inspection Rows", "Notes",
]

POLICY_SUMMARY_FIELDS = [
    "KV Policy", "Avg Compression Drop", "Avg Relative Drop", "Most Harmed Method", "Most Robust Method",
    "Needs Manual Inspection Rows", "Notes",
]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Run KV robustness pilot anchored to frozen full-KV v2.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--run_id", default=None)
    ap.add_argument("--tasks", default=None, help="Optional comma-separated task subset for recovery only.")
    ap.add_argument("--resume", action="store_true", help="Reuse completed task-method-policy artifacts in this output directory.")
    ap.add_argument("--validate-only", action="store_true", help="Validate reference alignment and profile caches without loading the model.")
    return ap.parse_args(argv)


def _sha256(value) -> str:
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _avg(rows: Iterable[dict], key: str):
    values = [row.get(key) for row in rows if row.get(key) not in (None, "")]
    return round(mean(values), 4) if values else None


def _as_float(value) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fmt(value, digits: int = 4) -> str:
    number = _as_float(value)
    if number is None:
        return ""
    return f"{number:.{digits}f}"


def _git_commit() -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=os.getcwd(), stderr=subprocess.DEVNULL, text=True
        ).strip() or None
    except Exception:
        return None


def _abs_path(path: str) -> str:
    return path if os.path.isabs(path) else os.path.abspath(path)


def _sample_key(sample_id, user_id) -> str:
    return json.dumps([str(sample_id or ""), str(user_id or "")], ensure_ascii=True, separators=(",", ":"))


def _reference_prediction_path(reference_root: str, manifest: dict, task: str, method: str) -> str:
    key = f"{task}__{method}__full_kv"
    candidates = []
    configured = (manifest.get("prediction_files") or {}).get(key)
    if configured:
        candidates.append(configured)
        if not os.path.isabs(configured):
            candidates.append(os.path.abspath(configured))
            candidates.append(os.path.join(reference_root, configured))
    candidates.append(os.path.join(reference_root, "predictions", task, f"{method}__full_kv.jsonl"))
    for path in candidates:
        if path and os.path.exists(path):
            return os.path.abspath(path)
    raise FileNotFoundError(f"Frozen reference prediction file missing for {key}: {candidates}")


def _reference_metric_path(reference_root: str, manifest: dict, task: str, method: str) -> str:
    key = f"{task}__{method}__full_kv"
    candidates = []
    configured = (manifest.get("metric_files") or {}).get(key)
    if configured:
        candidates.append(configured)
        if not os.path.isabs(configured):
            candidates.append(os.path.abspath(configured))
            candidates.append(os.path.join(reference_root, configured))
    candidates.append(os.path.join(reference_root, task, f"{method}__full_kv", "metrics.json"))
    for path in candidates:
        if path and os.path.exists(path):
            return os.path.abspath(path)
    raise FileNotFoundError(f"Frozen reference metrics file missing for {key}: {candidates}")


def _reference_debug_path(reference_root: str, manifest: dict, task: str, method: str) -> str:
    key = f"{task}__{method}__full_kv"
    candidates = []
    configured = (manifest.get("debug_prompt_files") or {}).get(key)
    if configured:
        candidates.append(configured)
        if not os.path.isabs(configured):
            candidates.append(os.path.abspath(configured))
            candidates.append(os.path.join(reference_root, configured))
    candidates.append(os.path.join(reference_root, "debug_prompts", task, f"{method}__full_kv_examples.jsonl"))
    for path in candidates:
        if path and os.path.exists(path):
            return os.path.abspath(path)
    raise FileNotFoundError(f"Frozen reference debug prompt file missing for {key}: {candidates}")


def _reference_entry(row: dict) -> dict:
    sample_id = str(row.get("sample_id", row.get("id", "")))
    user_id = str(row.get("user_id", ""))
    if not sample_id or not user_id:
        raise ValueError(f"Reference prediction is missing sample_id/user_id: {row}")
    return {
        "sample_id": sample_id,
        "user_id": user_id,
        "sample_key": _sample_key(sample_id, user_id),
        "target_sha256": _sha256(str(row.get("target", row.get("gold", "")))),
        "query_sha256": _sha256(str(row.get("input", ""))),
    }


def _load_reference(reference_root: str, tasks: List[str], expected_count: int) -> dict:
    root = _abs_path(reference_root)
    manifest_path = os.path.join(root, "run_manifest.json")
    check_path = os.path.join(root, "reproducibility_check.json")
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Frozen v2 run_manifest.json not found: {manifest_path}")
    if not os.path.exists(check_path):
        raise FileNotFoundError(f"Frozen v2 reproducibility_check.json not found: {check_path}")
    manifest = read_json(manifest_path)
    reference_check = read_json(check_path)
    if manifest.get("status") != "COMPLETED":
        raise ValueError(f"Frozen v2 manifest is not COMPLETED: {manifest.get('status')}")
    if reference_check.get("status") != "PASS":
        raise ValueError(f"Frozen v2 reproducibility check is not PASS: {reference_check.get('status')}")

    samples_by_task: Dict[str, List[dict]] = {}
    scores: Dict[Tuple[str, str], float] = {}
    predictions: Dict[Tuple[str, str], List[dict]] = {}
    debug_paths: Dict[Tuple[str, str], str] = {}
    prediction_paths: Dict[Tuple[str, str], str] = {}
    metric_paths: Dict[Tuple[str, str], str] = {}

    for task in tasks:
        reference_entries = None
        for method in REQUIRED_METHODS:
            pred_path = _reference_prediction_path(root, manifest, task, method)
            metric_path = _reference_metric_path(root, manifest, task, method)
            debug_path = _reference_debug_path(root, manifest, task, method)
            rows = read_jsonl(pred_path)
            if len(rows) != expected_count:
                raise ValueError(f"Frozen v2 {task}/{method} has {len(rows)} predictions, expected {expected_count}")
            entries = [_reference_entry(row) for row in rows]
            keys = [entry["sample_key"] for entry in entries]
            if len(set(keys)) != len(keys):
                raise ValueError(f"Frozen v2 {task}/{method} has duplicate sample_id/user_id pairs")
            if reference_entries is None:
                reference_entries = entries
            elif entries != reference_entries:
                raise ValueError(f"Frozen v2 sample manifest differs across methods for {task}")
            metric_row = read_json(metric_path)
            score = _as_float(metric_row.get("main_score"))
            if score is None:
                raise ValueError(f"Frozen v2 {task}/{method} metrics missing main_score")
            scores[(task, method)] = score
            predictions[(task, method)] = rows
            debug_paths[(task, method)] = debug_path
            prediction_paths[(task, method)] = pred_path
            metric_paths[(task, method)] = metric_path
        samples_by_task[task] = reference_entries or []

    return {
        "root": root,
        "manifest": manifest,
        "manifest_path": manifest_path,
        "check_path": check_path,
        "samples_by_task": samples_by_task,
        "scores": scores,
        "predictions": predictions,
        "debug_paths": debug_paths,
        "prediction_paths": prediction_paths,
        "metric_paths": metric_paths,
    }


def _current_sample_entry(sample: dict) -> dict:
    sample_id = str(sample.get("id", sample.get("sample_id", "")))
    user_id = str(sample.get("user_id", ""))
    return {
        "sample_id": sample_id,
        "user_id": user_id,
        "sample_key": _sample_key(sample_id, user_id),
        "target_sha256": _sha256(str(sample.get("target", ""))),
        "query_sha256": _sha256(str(sample.get("query", ""))),
    }


def _load_locked_samples(cfg: dict, reference: dict, task: str) -> Tuple[List[dict], List[dict]]:
    loaded = load_lamp_samples({
        "task": task,
        "split": cfg.get("split", "dev"),
        "split_type": cfg.get("split_type", "user"),
        "data_root": cfg.get("data_root", os.environ.get("DATA_ROOT", "data")),
        "max_samples": 0,
    })
    by_key: Dict[str, dict] = {}
    duplicates = []
    for sample in loaded:
        entry = _current_sample_entry(sample)
        key = entry["sample_key"]
        if key in by_key:
            duplicates.append(key)
        by_key[key] = sample
    if duplicates:
        raise ValueError(f"Current data has duplicate sample_id/user_id pairs for {task}: {duplicates[:3]}")

    locked = []
    manifest_rows = []
    for reference_entry in reference["samples_by_task"][task]:
        sample = by_key.get(reference_entry["sample_key"])
        if sample is None:
            raise ValueError(f"Current data is missing frozen v2 sample {reference_entry['sample_key']} for {task}")
        current = _current_sample_entry(sample)
        if current["target_sha256"] != reference_entry["target_sha256"]:
            raise ValueError(f"Target changed for frozen v2 sample {reference_entry['sample_key']} in {task}")
        if current["query_sha256"] != reference_entry["query_sha256"]:
            raise ValueError(f"Query changed for frozen v2 sample {reference_entry['sample_key']} in {task}")
        locked.append(sample)
        manifest_rows.append(dict(reference_entry))
    return locked, manifest_rows


def _prompt_config_mismatches(cfg: dict, reference_root: str) -> List[str]:
    reference_cfg_path = os.path.join(reference_root, "config.yaml")
    if not os.path.exists(reference_cfg_path):
        return [f"missing frozen config: {reference_cfg_path}"]
    frozen = read_yaml(reference_cfg_path)
    keys = [
        "tasks", "split", "split_type", "data_root", "max_samples", "seed", "model", "dtype", "device",
        "max_new_tokens", "temperature", "top_p", "do_sample", "attn_implementation", "prompt_methods",
        "icl_k", "icl_strategy", "rag_k", "retriever", "use_profile_cache", "profile_model",
        "majority_profile_cache_root", "proper_style_profile_cache_root", "profile_max_new_tokens",
        "profile_history_tokens", "max_profile_tokens", "max_history_tokens", "proper_style_pag_k",
        "proper_style_pag_retrieval_k", "proper_style_pag_history_tokens", "lamp2_label_space",
    ]
    mismatches = []
    for key in keys:
        if cfg.get(key) != frozen.get(key):
            mismatches.append(f"{key}: pilot={cfg.get(key)!r} frozen={frozen.get(key)!r}")
    return mismatches


def _profile_token_count(row: dict) -> int:
    value = row.get("profile_token_count")
    if value not in (None, ""):
        try:
            return int(float(value))
        except (TypeError, ValueError):
            pass
    return len(clean_text(row.get("profile", row.get("profile_text", ""))).split())


def _load_profile_caches(cfg: dict, reference: dict, task: str, samples: List[dict]) -> Tuple[dict, dict]:
    profiles_by_method: Dict[str, dict] = {"no_profile": {}, "icl_recent": {}, "rag": {}}
    checks = {}
    frozen_paths = reference["manifest"].get("profile_cache_paths") or {}
    required_users = {str(sample.get("user_id", sample.get("id", ""))) for sample in samples}
    for method in ("majority_profile_pag", "proper_style_pag"):
        method_cfg = v2._method_cfg(cfg, task, method)
        configured = _abs_path(str(method_cfg.get("profile_cache_path", "")))
        frozen_path = frozen_paths.get(f"{task}__{method}")
        if not frozen_path:
            raise ValueError(f"Frozen v2 manifest has no profile cache path for {task}/{method}")
        frozen_path = _abs_path(str(frozen_path))
        if configured != frozen_path:
            raise ValueError(
                f"Profile cache path changed for {task}/{method}: pilot={configured} frozen={frozen_path}"
            )
        if not os.path.exists(configured):
            raise FileNotFoundError(f"Required frozen profile cache is missing: {configured}")
        profiles = load_cached_profiles(configured)
        missing_users = sorted(required_users - set(profiles))
        if missing_users:
            raise ValueError(f"Frozen profile cache missing {len(missing_users)} users for {task}/{method}")
        counts = [_profile_token_count(row) for row in profiles.values()]
        profiles_by_method[method] = profiles
        checks[method] = {
            "profile_cache_path": configured,
            "frozen_v2_profile_cache_path": frozen_path,
            "num_cached_profiles": len(profiles),
            "required_locked_users": len(required_users),
            "missing_users": missing_users,
            "avg_profile_tokens": round(mean(counts), 4) if counts else 0.0,
            "cache_reused_read_only": True,
            "profile_generation_called": False,
        }
    return profiles_by_method, checks


def _policy_parameters(cfg: dict) -> Dict[str, dict]:
    kv = dict(cfg.get("kv") or {})
    budget = int(kv.get("kv_budget", 1024))
    sink_size = int(kv.get("sink_size", 4))
    recent_explicit = bool(kv.get("recent_size_explicit", False))
    raw_recent = kv.get("recent_size")
    recent_size = int(raw_recent) if recent_explicit and raw_recent is not None else None
    effective_recent = recent_size if recent_size is not None else max(0, budget - sink_size)
    heavy_ratio = float(kv.get("heavy_ratio", 0.5))
    recent_ratio = float(kv.get("recent_ratio", 0.5))
    total_ratio = heavy_ratio + recent_ratio
    norm_heavy = heavy_ratio / total_ratio if total_ratio > 0 else 0.5
    norm_recent = recent_ratio / total_ratio if total_ratio > 0 else 0.5
    return {
        "full_kv": {
            "kv_policy": "full_kv",
            "kv_budget": None,
            "configured_kv_budget": budget,
            "effective_kv_budget": None,
            "sink_size": None,
            "recent_size": None,
            "effective_recent_size": None,
            "heavy_ratio": None,
            "recent_ratio": None,
            "notes": POLICY_NOTES["full_kv"],
        },
        "streamingllm_approx": {
            "kv_policy": "streamingllm_approx",
            "kv_budget": budget,
            "configured_kv_budget": budget,
            "effective_kv_budget": sink_size + effective_recent,
            "sink_size": sink_size,
            "recent_size": recent_size,
            "recent_size_explicit": recent_explicit,
            "effective_recent_size": effective_recent,
            "heavy_ratio": None,
            "recent_ratio": None,
            "notes": POLICY_NOTES["streamingllm_approx"],
        },
        "h2o_shared": {
            "kv_policy": "h2o_shared",
            "kv_budget": budget,
            "configured_kv_budget": budget,
            "effective_kv_budget": budget,
            "sink_size": None,
            "recent_size": None,
            "effective_recent_size": max(1, int(budget * norm_recent)),
            "heavy_ratio": norm_heavy,
            "recent_ratio": norm_recent,
            "heavy_budget": max(0, budget - max(1, int(budget * norm_recent))),
            "shared_keep_indices_across_layers": True,
            "attention_score_layer_reduction": "mean_across_layers",
            "attention_score_head_reduction": "mean_across_heads",
            "notes": POLICY_NOTES["h2o_shared"],
        },
    }


def _build_policy(policy_name: str, params: dict):
    if policy_name == "full_kv":
        return FullKVPolicy()
    if policy_name == "streamingllm_approx":
        recent_size = params.get("recent_size") if params.get("recent_size_explicit") else None
        return StreamingLLMPolicy(
            kv_budget=int(params["kv_budget"]),
            sink_size=int(params["sink_size"]),
            recent_size=recent_size,
        )
    if policy_name == "h2o_shared":
        return H2OPolicy(
            kv_budget=int(params["kv_budget"]),
            heavy_ratio=float(params["heavy_ratio"]),
            recent_ratio=float(params["recent_ratio"]),
        )
    raise ValueError(f"Unsupported KV policy for this pilot: {policy_name}")


def _policy_debug_summary(policy) -> dict:
    raw = dict(getattr(policy, "last_debug", {}) or {})
    keys = [
        "method_semantics", "whether_rope_reindexed", "reason_not_strict", "sink_size", "recent_size",
        "effective_kv_budget", "shared_keep_indices_across_layers", "attention_score_source",
        "attention_score_layer_reduction", "attention_score_head_reduction", "heavy_budget", "recent_budget",
        "num_heavy", "num_recent", "num_kept_tokens", "num_evicted_tokens", "budget_satisfied",
    ]
    return {key: raw.get(key) for key in keys if key in raw}


def _plain_token_count(model: HFLMWrapper, text: str) -> int:
    if not text:
        return 0
    return int(len(model.tokenizer(text, add_special_tokens=False).get("input_ids", [])))


def _reference_debug_prompts(reference: dict, task: str, method: str) -> Dict[str, str]:
    rows = read_jsonl(reference["debug_paths"][(task, method)])
    return {
        _sample_key(row.get("sample_id", row.get("id", "")), row.get("user_id", "")): str(row.get("prompt", ""))
        for row in rows
    }


def _build_prompt_items(
    cfg: dict,
    task: str,
    method: str,
    spec,
    samples: List[dict],
    profiles: dict,
    model: HFLMWrapper,
) -> List[dict]:
    method_cfg = v2._method_cfg(cfg, task, method)
    items = []
    for sample in samples:
        build = build_prompt(spec, sample, task, method_cfg, profiles)
        prompt = build["prompt"]
        instruction = task_instruction(task, sample, method_cfg)
        leak, gold_candidate = fullkv_base._gold_leak(task, instruction, sample.get("target", ""))
        items.append({
            "sample": sample,
            "build": build,
            "prompt": prompt,
            "prompt_sha256": _sha256(prompt),
            "prompt_tokens": model.count_prompt_tokens(prompt),
            "profile_tokens": _plain_token_count(model, build.get("profile", "")),
            "history_tokens": _plain_token_count(model, build.get("history_text", "")),
            "gold_label_in_current_instruction": leak,
            "gold_appears_only_as_candidate": gold_candidate,
        })
    return items


def _artifact_paths(run_root: str, task: str, method: str, policy: str) -> dict:
    key = f"{method}__{policy}"
    combo_root = ensure_dir(os.path.join(run_root, task, key))
    return {
        "output_dir": combo_root,
        "predictions": os.path.join(combo_root, "predictions.jsonl"),
        "generation_stats": os.path.join(combo_root, "generation_stats.jsonl"),
        "kv_stats": os.path.join(combo_root, "kv_stats.jsonl"),
        "debug_prompts": os.path.join(combo_root, "debug_prompts.jsonl"),
        "metrics": os.path.join(combo_root, "metrics.json"),
        "failure": os.path.join(combo_root, "failure.json"),
        "flat_predictions": os.path.join(ensure_dir(os.path.join(run_root, "predictions", task)), f"{key}.jsonl"),
        "flat_generation_stats": os.path.join(ensure_dir(os.path.join(run_root, "generation_stats", task)), f"{key}.jsonl"),
        "flat_kv_stats": os.path.join(ensure_dir(os.path.join(run_root, "kv_stats", task)), f"{key}.jsonl"),
        "flat_debug_prompts": os.path.join(ensure_dir(os.path.join(run_root, "debug_prompts", task)), f"{key}_examples.jsonl"),
    }


def _write_combo_failure(paths: dict, predictions: List[dict], generation_stats: List[dict], kv_stats: List[dict], error: Exception) -> None:
    if predictions:
        write_jsonl(os.path.join(paths["output_dir"], "partial_predictions.jsonl"), predictions)
    if generation_stats:
        write_jsonl(os.path.join(paths["output_dir"], "partial_generation_stats.jsonl"), generation_stats)
    if kv_stats:
        write_jsonl(os.path.join(paths["output_dir"], "partial_kv_stats.jsonl"), kv_stats)
    write_json(paths["failure"], {
        "status": "FAILED",
        "error_type": type(error).__name__,
        "error": str(error),
        "traceback": traceback.format_exc(),
        "partial_prediction_count": len(predictions),
        "partial_generation_stat_count": len(generation_stats),
        "partial_kv_stat_count": len(kv_stats),
    })


def _run_combo(
    *,
    run_id: str,
    task: str,
    method: str,
    policy_name: str,
    policy_params: dict,
    prompt_items: List[dict],
    reference: dict,
    model: HFLMWrapper,
    debug_samples: int,
    paths: dict,
    logger: Logger,
) -> Tuple[dict, List[dict]]:
    task_kind = task_type(task)
    metric_name = main_metric(task_kind)
    metric_dir = metric_direction(metric_name)
    policy = _build_policy(policy_name, policy_params)
    reference_debug = _reference_debug_prompts(reference, task, method)
    predictions: List[dict] = []
    generation_stats: List[dict] = []
    kv_rows: List[dict] = []
    debug_rows: List[dict] = []

    try:
        for index, item in enumerate(prompt_items, start=1):
            sample = item["sample"]
            build = item["build"]
            prompt = item["prompt"]
            prediction, stats = model.generate_with_policy(prompt, policy)
            parsed = parse_prediction(prediction, task) if task_kind in {"classification", "rating_regression"} else prediction
            key = _sample_key(sample.get("id", sample.get("sample_id", "")), sample.get("user_id", ""))
            prediction_row = {
                "id": sample.get("id"),
                "sample_id": sample.get("id", sample.get("sample_id")),
                "user_id": sample.get("user_id"),
                "reference_sample_key": key,
                "task": task,
                "prompt_method": method,
                "kv_policy": policy_name,
                "kv_method": policy_name,
                "input": sample.get("query", ""),
                "prediction": prediction,
                "parsed_prediction": parsed,
                "gold": sample.get("target", ""),
                "target": sample.get("target", ""),
                "main_metric": metric_name,
                "metric_direction": metric_dir,
                "prompt_sha256": item["prompt_sha256"],
                "selected_history_ids": build.get("selected_history_ids", []),
                "retrieved_history_ids": build.get("retrieved_history_ids", []),
                "actual_selected_k": build.get("actual_selected_k"),
                "history_source": build.get("history_source", ""),
            }
            predictions.append(prediction_row)
            kv_row = kv_retention_row(
                task=task,
                sample=sample,
                prompt_method=method,
                kv_method=policy_name,
                prompt=prompt,
                prompt_tokens=item["prompt_tokens"],
                stats=stats,
                policy=policy,
                cfg=policy_params,
            )
            kv_row.update({
                "kv_policy": policy_name,
                "configured_kv_budget": policy_params.get("configured_kv_budget"),
                "effective_kv_budget": policy_params.get("effective_kv_budget"),
                "effective_recent_size": policy_params.get("effective_recent_size"),
                "recent_ratio": policy_params.get("recent_ratio"),
                "policy_debug": _policy_debug_summary(policy),
            })
            kv_rows.append(kv_row)
            generation_stats.append({
                "id": sample.get("id"),
                "sample_id": sample.get("id", sample.get("sample_id")),
                "user_id": sample.get("user_id"),
                "task": task,
                "prompt_method": method,
                "kv_policy": policy_name,
                "prompt_sha256": item["prompt_sha256"],
                "prompt_tokens": item["prompt_tokens"],
                "profile_tokens": item["profile_tokens"],
                "history_tokens": item["history_tokens"],
                "retrieved_items": len(build.get("retrieved_history_ids", []) or []),
                "latency": stats.get("latency"),
                "tokens_per_second": stats.get("tokens_per_second"),
                "peak_memory": stats.get("peak_memory"),
                "original_prompt_kv_len": stats.get("original_prompt_kv_len"),
                "retained_kv_len": stats.get("retained_kv_len"),
                "retained_prompt_kv_len": stats.get("retained_prompt_kv_len"),
                "final_cache_len": stats.get("final_cache_len"),
                "generated_tokens": stats.get("generated_tokens"),
                "compression_ratio": stats.get("compression_ratio"),
                "selected_history_ids": build.get("selected_history_ids", []),
                "retrieved_history_ids": build.get("retrieved_history_ids", []),
                "actual_selected_k": build.get("actual_selected_k"),
                "history_source": build.get("history_source", ""),
            })
            if index <= debug_samples:
                reference_prompt = reference_debug.get(key)
                debug_row = {
                    "sample_id": sample.get("id", sample.get("sample_id")),
                    "user_id": sample.get("user_id"),
                    "task": task,
                    "prompt_method": method,
                    "kv_policy": policy_name,
                    "kv_method": policy_name,
                    "prompt": prompt,
                    "prompt_sha256": item["prompt_sha256"],
                    "reference_prompt_sha256": _sha256(reference_prompt) if reference_prompt is not None else "",
                    "reference_prompt_match": reference_prompt == prompt,
                    "gold": sample.get("target", ""),
                    "gold_label_in_current_instruction": item["gold_label_in_current_instruction"],
                    "gold_appears_only_as_candidate": item["gold_appears_only_as_candidate"],
                    "selected_history_ids": build.get("selected_history_ids", []),
                    "retrieved_history_ids": build.get("retrieved_history_ids", []),
                    "history_candidate_ids": build.get("history_candidate_ids", []),
                    "retrieval_scores": build.get("retrieval_scores", []),
                    "requested_k": build.get("requested_k"),
                    "actual_selected_k": build.get("actual_selected_k"),
                    "history_source": build.get("history_source", ""),
                    "profile": build.get("profile", ""),
                    "profile_prompt": build.get("profile_prompt", ""),
                }
                debug_row.update(v2._debug_flags(debug_row, prompt, build, task))
                debug_rows.append(debug_row)
            if index % 25 == 0 or index == len(prompt_items):
                logger.log(f"{task} {method}__{policy_name} progress {index}/{len(prompt_items)}")
    except Exception as exc:
        _write_combo_failure(paths, predictions, generation_stats, kv_rows, exc)
        raise

    metric_values = fullkv_base._score(
        task, task_kind, [row["prediction"] for row in predictions], [row["target"] for row in predictions]
    )
    peak_values = [row.get("peak_memory") for row in generation_stats if row.get("peak_memory") is not None]
    tps_values = [row.get("tokens_per_second") for row in generation_stats if row.get("tokens_per_second") is not None]
    row = {
        "task": task,
        "prompt_method": method,
        "kv_policy": policy_name,
        "kv_method": policy_name,
        "main_metric": metric_name,
        "metric_direction": metric_dir,
        "main_score": round(float(metric_values.get(metric_name, 0.0)), 4),
        "accuracy": metric_values.get("accuracy"),
        "macro_f1": metric_values.get("macro_f1"),
        "rouge_1": metric_values.get("rouge_1"),
        "rouge_l": metric_values.get("rouge_l"),
        "mae": metric_values.get("mae"),
        "rmse": metric_values.get("rmse"),
        "personalization_gain": "",
        "full_kv_reference_score": reference["scores"].get((task, method)),
        "pilot_full_kv_score": "",
        "full_kv_reproduction_delta": "",
        "full_kv_alignment_status": "PENDING",
        "compression_drop": "",
        "relative_drop": "",
        "needs_manual_inspection": False,
        "kv_budget": policy_params.get("kv_budget"),
        "configured_kv_budget": policy_params.get("configured_kv_budget"),
        "effective_kv_budget": policy_params.get("effective_kv_budget"),
        "sink_size": policy_params.get("sink_size"),
        "recent_size": policy_params.get("recent_size"),
        "effective_recent_size": policy_params.get("effective_recent_size"),
        "heavy_ratio": policy_params.get("heavy_ratio"),
        "recent_ratio": policy_params.get("recent_ratio"),
        "avg_prompt_tokens": _avg(generation_stats, "prompt_tokens"),
        "avg_profile_tokens": _avg(generation_stats, "profile_tokens"),
        "avg_history_tokens": _avg(generation_stats, "history_tokens"),
        "avg_retrieved_items": _avg(generation_stats, "retrieved_items"),
        "avg_original_prompt_kv_len": _avg(generation_stats, "original_prompt_kv_len"),
        "avg_retained_kv_len": _avg(generation_stats, "retained_kv_len"),
        "compression_ratio": _avg(generation_stats, "compression_ratio"),
        "compression_triggered": False,
        "compression_status": "PENDING",
        "avg_compression_ratio": "",
        "avg_retention_drop_tokens": "",
        "instruction_tail_check_pass_rate": "",
        "query_tail_check_pass_rate": "",
        "tail_retention_pass_rate": "",
        "compression_trigger_rate": "",
        "kv_memory_note": "",
        "latency": _avg(generation_stats, "latency"),
        "tokens_per_second": round(mean(tps_values), 4) if tps_values else None,
        "peak_memory": max(peak_values) if peak_values else None,
        "full_kv_prediction_match_rate": "",
        "run_id": run_id,
        "output_dir": paths["output_dir"],
        "notes": POLICY_NOTES[policy_name],
    }
    write_jsonl(paths["predictions"], predictions)
    write_jsonl(paths["generation_stats"], generation_stats)
    write_jsonl(paths["kv_stats"], kv_rows)
    write_jsonl(paths["debug_prompts"], debug_rows)
    write_jsonl(paths["flat_predictions"], predictions)
    write_jsonl(paths["flat_generation_stats"], generation_stats)
    write_jsonl(paths["flat_kv_stats"], kv_rows)
    write_jsonl(paths["flat_debug_prompts"], debug_rows)
    write_json(paths["metrics"], row)
    write_json(os.path.join(paths["output_dir"], "artifact_references.json"), paths)
    return row, kv_rows


def _apply_final_metrics(rows: List[dict], reference: dict, tolerance: float) -> None:
    full_by_task_method = {
        (row["task"], row["prompt_method"]): row
        for row in rows
        if row.get("kv_policy") == "full_kv"
    }
    no_profile_full = {
        row["task"]: _as_float(row.get("main_score"))
        for row in rows
        if row.get("kv_policy") == "full_kv" and row.get("prompt_method") == "no_profile"
    }
    for row in rows:
        task_method = (row["task"], row["prompt_method"])
        reference_score = _as_float(reference["scores"].get(task_method))
        score = _as_float(row.get("main_score"))
        pilot_full = full_by_task_method.get(task_method)
        pilot_full_score = _as_float(pilot_full.get("main_score")) if pilot_full else None
        row["full_kv_reference_score"] = reference_score
        row["pilot_full_kv_score"] = pilot_full_score
        if reference_score is not None and pilot_full_score is not None:
            delta = round(pilot_full_score - reference_score, 4)
            row["full_kv_reproduction_delta"] = delta
            row["full_kv_alignment_status"] = "PASS" if abs(delta) <= tolerance else "FAIL"
        else:
            row["full_kv_reproduction_delta"] = ""
            row["full_kv_alignment_status"] = "FAIL"

        no_score = no_profile_full.get(row["task"])
        if no_score is None or score is None:
            row["personalization_gain"] = ""
        elif row.get("metric_direction") == "lower_is_better":
            row["personalization_gain"] = round(no_score - score, 4)
        else:
            row["personalization_gain"] = round(score - no_score, 4)
        if row.get("prompt_method") == "no_profile" and row["personalization_gain"] != "":
            row["personalization_gain"] = 0.0

        if row.get("kv_policy") == "full_kv":
            row["compression_drop"] = 0.0
            row["relative_drop"] = 0.0
        elif reference_score is None or score is None:
            row["compression_drop"] = ""
            row["relative_drop"] = ""
        else:
            if row.get("metric_direction") == "lower_is_better":
                drop = round(score - reference_score, 4)
            else:
                drop = round(reference_score - score, 4)
            row["compression_drop"] = drop
            row["relative_drop"] = round(drop / abs(reference_score), 6) if reference_score != 0 else ""
        drop = _as_float(row.get("compression_drop"))
        row["needs_manual_inspection"] = bool(row.get("kv_policy") != "full_kv" and drop is not None and drop < 0)
        notes = [POLICY_NOTES[row["kv_policy"]]]
        if row.get("kv_policy") == "full_kv":
            notes.append("Alignment gate: this score must match the frozen v2 reference within tolerance.")
        if row.get("compression_status") in {"NO_COMPRESSION_TRIGGERED_SHORT_PROMPT", "PARTIAL_COMPRESSION"}:
            notes.append(f"KV status is {row.get('compression_status')}; interpret the drop with trigger coverage.")
        if row["needs_manual_inspection"]:
            notes.append("Negative compression_drop requires manual inspection; do not claim compression improved performance.")
        row["notes"] = " ".join(notes)

    for task_method, full_row in full_by_task_method.items():
        reference_rows = reference["predictions"].get(task_method, [])
        output_path = os.path.join(full_row["output_dir"], "predictions.jsonl")
        output_rows = read_jsonl(output_path) if os.path.exists(output_path) else []
        if not reference_rows or len(reference_rows) != len(output_rows):
            full_row["full_kv_prediction_match_rate"] = ""
            continue
        matches = sum(
            str(left.get("prediction", "")) == str(right.get("prediction", ""))
            for left, right in zip(reference_rows, output_rows)
        )
        full_row["full_kv_prediction_match_rate"] = round(matches / len(output_rows), 4)


def _robustness_table_rows(rows: List[dict]) -> List[dict]:
    out = []
    for row in rows:
        budget = "unbounded" if row.get("kv_policy") == "full_kv" else row.get("effective_kv_budget")
        out.append({
            "Task": row.get("task"),
            "Metric": f"{row.get('main_metric')} ({'lower' if row.get('metric_direction') == 'lower_is_better' else 'higher'} is better)",
            "Method": row.get("prompt_method"),
            "KV Policy": row.get("kv_policy"),
            "Score": row.get("main_score"),
            "FullKV Reference Score": row.get("full_kv_reference_score"),
            "Pilot FullKV Score": row.get("pilot_full_kv_score"),
            "FullKV Reproduction Delta": row.get("full_kv_reproduction_delta"),
            "Compression Drop": row.get("compression_drop"),
            "Relative Drop": row.get("relative_drop"),
            "Needs Manual Inspection": row.get("needs_manual_inspection"),
            "KV Budget": budget,
            "Compression Status": row.get("compression_status"),
            "Notes": row.get("notes"),
        })
    return out


def _render_markdown_table(title: str, fields: List[str], rows: List[dict]) -> str:
    lines = [f"# {title}", "", "| " + " | ".join(fields) + " |", "|" + "|".join(["---"] * len(fields)) + "|"]
    for row in rows:
        cells = []
        for field in fields:
            value = row.get(field, "")
            if field in {"Score", "FullKV Reference Score", "Pilot FullKV Score", "FullKV Reproduction Delta", "Compression Drop", "Avg Compression Drop"}:
                value = _fmt(value)
            elif field in {"Relative Drop", "Avg Relative Drop"}:
                value = _fmt(value, digits=6)
            cells.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _method_summary(rows: List[dict]) -> List[dict]:
    compressed = [row for row in rows if row.get("kv_policy") != "full_kv"]
    summaries = []
    for method in REQUIRED_METHODS:
        method_rows = [row for row in compressed if row.get("prompt_method") == method]
        drops = [_as_float(row.get("compression_drop")) for row in method_rows]
        drops = [value for value in drops if value is not None]
        relatives = [_as_float(row.get("relative_drop")) for row in method_rows]
        relatives = [value for value in relatives if value is not None]
        sortable = [row for row in method_rows if _as_float(row.get("relative_drop")) is not None]
        worst = max(sortable, key=lambda row: _as_float(row.get("relative_drop"))) if sortable else None
        by_policy = {}
        for policy in ("streamingllm_approx", "h2o_shared"):
            values = [_as_float(row.get("relative_drop")) for row in method_rows if row.get("kv_policy") == policy]
            values = [value for value in values if value is not None]
            if values:
                by_policy[policy] = mean(values)
        best_policy = min(by_policy, key=by_policy.get) if by_policy else ""
        summaries.append({
            "Method": method,
            "Avg Compression Drop": round(mean(drops), 4) if drops else "",
            "Avg Relative Drop": round(mean(relatives), 6) if relatives else "",
            "Worst Task": worst.get("task", "") if worst else "",
            "Worst Policy": worst.get("kv_policy", "") if worst else "",
            "Best Robustness Policy": best_policy,
            "Needs Manual Inspection Rows": sum(bool(row.get("needs_manual_inspection")) for row in method_rows),
            "Notes": "Unweighted descriptive average across task metrics; inspect task-level rows before cross-metric conclusions.",
        })
    return summaries


def _policy_summary(rows: List[dict]) -> List[dict]:
    summaries = []
    for policy in REQUIRED_POLICIES:
        policy_rows = [row for row in rows if row.get("kv_policy") == policy]
        drops = [_as_float(row.get("compression_drop")) for row in policy_rows]
        drops = [value for value in drops if value is not None]
        relatives = [_as_float(row.get("relative_drop")) for row in policy_rows]
        relatives = [value for value in relatives if value is not None]
        by_method = {}
        for method in REQUIRED_METHODS:
            values = [_as_float(row.get("relative_drop")) for row in policy_rows if row.get("prompt_method") == method]
            values = [value for value in values if value is not None]
            if values:
                by_method[method] = mean(values)
        most_harmed = max(by_method, key=by_method.get) if by_method else ""
        most_robust = min(by_method, key=by_method.get) if by_method else ""
        summaries.append({
            "KV Policy": policy,
            "Avg Compression Drop": round(mean(drops), 4) if drops else "",
            "Avg Relative Drop": round(mean(relatives), 6) if relatives else "",
            "Most Harmed Method": most_harmed,
            "Most Robust Method": most_robust,
            "Needs Manual Inspection Rows": sum(bool(row.get("needs_manual_inspection")) for row in policy_rows),
            "Notes": POLICY_NOTES[policy],
        })
    return summaries


def _write_tables(run_root: str, rows: List[dict]) -> dict:
    robustness_rows = _robustness_table_rows(rows)
    drop_rows = [row for row in robustness_rows if row.get("KV Policy") != "full_kv"]
    method_rows = _method_summary(rows)
    policy_rows = _policy_summary(rows)
    paths = {
        "kv_robustness_table_csv": os.path.join(run_root, "kv_robustness_table.csv"),
        "kv_robustness_table_md": os.path.join(run_root, "kv_robustness_table.md"),
        "compression_drop_table_csv": os.path.join(run_root, "compression_drop_table.csv"),
        "compression_drop_table_md": os.path.join(run_root, "compression_drop_table.md"),
        "method_robustness_summary_csv": os.path.join(run_root, "method_robustness_summary.csv"),
        "method_robustness_summary_md": os.path.join(run_root, "method_robustness_summary.md"),
        "policy_summary_csv": os.path.join(run_root, "policy_summary.csv"),
        "policy_summary_md": os.path.join(run_root, "policy_summary.md"),
    }
    write_csv(paths["kv_robustness_table_csv"], robustness_rows, ROBUSTNESS_TABLE_FIELDS)
    with open(paths["kv_robustness_table_md"], "w", encoding="utf-8") as handle:
        handle.write(_render_markdown_table("KV Robustness Pilot v2", ROBUSTNESS_TABLE_FIELDS, robustness_rows))
        handle.write("\n" + POLICY_NOTES["streamingllm_approx"] + "\n\n" + POLICY_NOTES["h2o_shared"] + "\n")
    write_csv(paths["compression_drop_table_csv"], drop_rows, DROP_TABLE_FIELDS)
    with open(paths["compression_drop_table_md"], "w", encoding="utf-8") as handle:
        handle.write(_render_markdown_table("Compression Drop Table", DROP_TABLE_FIELDS, drop_rows))
        handle.write("\n`drop < 0` rows are marked `needs_manual_inspection`; they are not interpreted as compression improvements.\n")
    write_csv(paths["method_robustness_summary_csv"], method_rows, METHOD_SUMMARY_FIELDS)
    with open(paths["method_robustness_summary_md"], "w", encoding="utf-8") as handle:
        handle.write(_render_markdown_table("Method Robustness Summary", METHOD_SUMMARY_FIELDS, method_rows))
    write_csv(paths["policy_summary_csv"], policy_rows, POLICY_SUMMARY_FIELDS)
    with open(paths["policy_summary_md"], "w", encoding="utf-8") as handle:
        handle.write(_render_markdown_table("Policy Summary", POLICY_SUMMARY_FIELDS, policy_rows))
        handle.write("\n" + POLICY_NOTES["streamingllm_approx"] + "\n\n" + POLICY_NOTES["h2o_shared"] + "\n")
    return paths


def _initial_manifest(cfg: dict, args, run_id: str, run_root: str, selected_tasks: List[str], policy_params: dict) -> dict:
    job_id = os.environ.get("SLURM_JOB_ID", "")
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_id": run_id,
        "git_commit": _git_commit(),
        "config_path": _abs_path(args.config),
        "output_dir": run_root,
        "reference_output_dir": _abs_path(str(cfg.get("reference_output_dir"))),
        "selected_task_list": selected_tasks,
        "required_task_list": REQUIRED_TASKS,
        "full_matrix_scope": selected_tasks == REQUIRED_TASKS,
        "method_list": list(cfg.get("prompt_methods", [])),
        "kv_policy_list": list(cfg.get("kv_policies", [])),
        "model_path": cfg.get("model"),
        "model_generation_config": {
            key: cfg.get(key)
            for key in ("dtype", "device", "max_new_tokens", "temperature", "top_p", "do_sample", "attn_implementation")
        },
        "sample_limit": cfg.get("max_samples"),
        "split": cfg.get("split"),
        "split_type": cfg.get("split_type"),
        "policy_configs": policy_params,
        "method_definitions": METHOD_DEFINITIONS,
        "policy_approximation_notes": POLICY_NOTES,
        "window_kv_included": False,
        "strict_policy_reimplementation_attempted": False,
        "profile_generation_called": False,
        "resume": bool(args.resume),
        "slurm_job_ids": [job_id] if job_id else [],
        "slurm_logs": {
            "stdout": f"logs/kv_robustness/kv_robustness_v2_{job_id}.out" if job_id else "",
            "stderr": f"logs/kv_robustness/kv_robustness_v2_{job_id}.err" if job_id else "",
        },
        "status": "RUNNING",
        "status_per_task_method_policy": {},
        "failure_records": {},
        "sample_manifests": {},
        "profile_cache_reuse": {},
        "artifact_files": {},
        "table_paths": {},
    }


def _preflight(cfg: dict, selected_tasks: List[str], reference: dict, locked_rows: dict, profile_checks: dict) -> dict:
    checks = []

    def add(name: str, ok: bool, note: str = ""):
        checks.append({"name": name, "status": "PASS" if ok else "FAIL", "note": note})

    methods = list(cfg.get("prompt_methods", []))
    policies = list(cfg.get("kv_policies", []))
    expected_count = int(cfg.get("max_samples", 0) or 0)
    add("selected_tasks_supported", bool(selected_tasks) and set(selected_tasks).issubset(set(REQUIRED_TASKS)), str(selected_tasks))
    add("prompt_methods_match_frozen_v2", methods == REQUIRED_METHODS, str(methods))
    add("kv_policies_exact", policies == REQUIRED_POLICIES, str(policies))
    add("window_kv_excluded", "window_kv" not in policies, str(policies))
    add("no_pag_rag_or_new_selector", "pag_rag" not in methods and "pag" not in methods, str(methods))
    add("proper_style_pag_top1", int(cfg.get("proper_style_pag_k", 1) or 1) == 1, str(cfg.get("proper_style_pag_k")))
    add("frozen_v2_reference_completed", reference["manifest"].get("status") == "COMPLETED")
    add("frozen_v2_reference_check_pass", read_json(reference["check_path"]).get("status") == "PASS")
    mismatches = _prompt_config_mismatches(cfg, reference["root"])
    add("prompt_configuration_matches_frozen_v2", not mismatches, "; ".join(mismatches[:4]))
    for task in selected_tasks:
        entries = locked_rows.get(task, [])
        add(f"{task}: locked_reference_sample_count", len(entries) == expected_count, str(len(entries)))
        add(f"{task}: sample_ids_unique", len({row['sample_key'] for row in entries}) == len(entries), str(len(entries)))
        for method in ("majority_profile_pag", "proper_style_pag"):
            check = (profile_checks.get(task) or {}).get(method, {})
            add(
                f"{task}: {method}_frozen_profile_cache_reused",
                bool(check.get("cache_reused_read_only")) and not check.get("missing_users"),
                str(check.get("profile_cache_path", "")),
            )
    if "LaMP-2" in selected_tasks:
        sample = locked_rows["LaMP-2"][0]
        # The locked manifest alone cannot show the template text; the final debug check does.
        add("LaMP-2: local_article_news_locked", bool(sample.get("query_sha256")), "locked frozen v2 LaMP-2 samples")
    add("LaMP-3: mae_lower_is_better", main_metric(task_type("LaMP-3")) == "mae" and metric_direction("mae") == "lower_is_better")
    add("LaMP-7: paraphrasing_task_locked", "LaMP-7" not in selected_tasks or bool(locked_rows["LaMP-7"]))
    return {
        "status": "PASS" if all(check["status"] == "PASS" for check in checks) else "FAIL",
        "checks": checks,
        "failed_items": [check for check in checks if check["status"] == "FAIL"],
        "suggested_fix": [
            "Do not run compressed policies until the frozen reference, prompt config, profile caches, and sample manifests align."
        ] if any(check["status"] == "FAIL" for check in checks) else [],
    }


def _write_simple_check(run_root: str, preflight: dict) -> None:
    report = {
        "status": "FAIL",
        "checks": preflight.get("checks", []),
        "failed_items": preflight.get("failed_items", []),
        "suggested_fix": preflight.get("suggested_fix", []),
    }
    write_json(os.path.join(run_root, "kv_reproducibility_check.json"), report)
    lines = ["# KV Robustness Pilot v2 Reproducibility Check", "", "status: FAIL", "", "## Failed Items", ""]
    lines.extend(f"- {item['name']}: {item.get('note', '')}" for item in report["failed_items"])
    lines.extend(["", "## Suggested Fix", ""])
    lines.extend(f"- {item}" for item in report["suggested_fix"])
    with open(os.path.join(run_root, "kv_reproducibility_check.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def _load_resume_row(paths: dict) -> Optional[dict]:
    if not (os.path.exists(paths["metrics"]) and os.path.exists(paths["predictions"]) and os.path.exists(paths["kv_stats"])):
        return None
    try:
        return read_json(paths["metrics"])
    except Exception:
        return None


def _release_cuda_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def main(argv=None):
    args = parse_args(argv)
    cfg = read_yaml(args.config)
    configured_tasks = [normalize_task(task) for task in cfg.get("tasks", [])]
    selected_tasks = [normalize_task(task) for task in args.tasks.split(",") if task.strip()] if args.tasks else configured_tasks
    run_id = args.run_id or os.environ.get("RUN_ID") or timestamp_id()
    run_root = _abs_path(f"{cfg.get('output_root', 'outputs/kv_robustness_pilot_v2')}_{run_id}")

    expected_count = int(cfg.get("max_samples", 0) or 0)
    if expected_count <= 0:
        raise SystemExit("kv_robustness_pilot_v2 requires a positive frozen max_samples value")
    reference = _load_reference(str(cfg.get("reference_output_dir", "")), selected_tasks, expected_count)
    locked_samples = {}
    locked_rows = {}
    profile_maps = {}
    profile_checks = {}
    for task in selected_tasks:
        samples, sample_rows = _load_locked_samples(cfg, reference, task)
        locked_samples[task] = samples
        locked_rows[task] = sample_rows
        profiles, checks = _load_profile_caches(cfg, reference, task, samples)
        profile_maps[task] = profiles
        profile_checks[task] = checks

    preflight = _preflight(cfg, selected_tasks, reference, locked_rows, profile_checks)
    if args.validate_only:
        print(json.dumps({"status": preflight["status"], "checks": preflight["checks"]}, ensure_ascii=False, indent=2))
        if preflight["status"] != "PASS":
            raise SystemExit("KV robustness pilot validation failed")
        return

    ensure_dir(run_root)
    shutil.copyfile(_abs_path(args.config), os.path.join(run_root, "config.yaml"))
    policy_params = _policy_parameters(cfg)
    manifest_path = os.path.join(run_root, "run_manifest.json")
    if args.resume and os.path.exists(manifest_path):
        manifest = read_json(manifest_path)
        manifest["resume"] = True
        manifest["status"] = "RUNNING"
    else:
        manifest = _initial_manifest(cfg, args, run_id, run_root, selected_tasks, policy_params)
    manifest["reference_manifest_path"] = reference["manifest_path"]
    manifest["reference_check_path"] = reference["check_path"]
    manifest["reference_slurm_job_ids"] = reference["manifest"].get("slurm_job_ids", [])
    manifest["preflight_check_path"] = os.path.join(run_root, "preflight_check.json")
    manifest["profile_cache_reuse"] = profile_checks
    for task in selected_tasks:
        path = os.path.join(ensure_dir(os.path.join(run_root, "sample_manifests")), f"{task}.json")
        payload = {
            "task": task,
            "reference_output_dir": reference["root"],
            "reference_prediction_paths": {
                method: reference["prediction_paths"][(task, method)] for method in REQUIRED_METHODS
            },
            "sample_count": len(locked_rows[task]),
            "sample_ids_sha256": _sha256(locked_rows[task]),
            "samples": locked_rows[task],
        }
        write_json(path, payload)
        manifest["sample_manifests"][task] = path
    write_json(os.path.join(run_root, "preflight_check.json"), preflight)
    write_json(os.path.join(run_root, "profile_cache_reuse_check.json"), profile_checks)
    write_json(manifest_path, manifest)
    if preflight["status"] != "PASS":
        _write_simple_check(run_root, preflight)
        manifest["status"] = "FAILED_PREFLIGHT"
        manifest["kv_reproducibility_check_status"] = "FAIL"
        manifest["check_report_path"] = os.path.join(run_root, "kv_reproducibility_check.json")
        write_json(manifest_path, manifest)
        raise SystemExit("KV robustness pilot preflight failed")

    print(f"project_root={os.getcwd()}")
    print(f"config={args.config}")
    print(f"run_id={run_id}")
    print(f"output_dir={run_root}")
    print(f"reference_output_dir={reference['root']}")
    print(f"tasks={selected_tasks}")
    print(f"prompt_methods={cfg.get('prompt_methods')}")
    print(f"kv_policies={cfg.get('kv_policies')}")
    print(f"kv_policy_params={json.dumps(policy_params, sort_keys=True)}")

    set_seed(int(cfg.get("seed", 42) or 42))
    logger = Logger(os.path.join(run_root, "logs.txt"))
    model = HFLMWrapper(fullkv_base._as_model_cfg(cfg))
    specs = {spec.display_name: spec for spec in [resolve_prompt_method(method, cfg) for method in REQUIRED_METHODS]}
    debug_samples = int(cfg.get("debug_samples_per_method", 10) or 10)
    all_rows: List[dict] = []
    all_kv_rows: List[dict] = []

    for task in selected_tasks:
        task_dir = ensure_dir(os.path.join(run_root, task))
        prompt_items_by_method = {}
        for method in REQUIRED_METHODS:
            logger.log(f"building locked prompts task={task} method={method}")
            prompt_items_by_method[method] = _build_prompt_items(
                cfg, task, method, specs[method], locked_samples[task], profile_maps[task].get(method, {}), model
            )
        for method in REQUIRED_METHODS:
            for policy_name in REQUIRED_POLICIES:
                key = f"{task}__{method}__{policy_name}"
                paths = _artifact_paths(run_root, task, method, policy_name)
                if args.resume:
                    resume_row = _load_resume_row(paths)
                    if resume_row is not None:
                        logger.log(f"resume reuse completed artifact {key}")
                        all_rows.append(resume_row)
                        all_kv_rows.extend(read_jsonl(paths["kv_stats"]))
                        manifest["status_per_task_method_policy"][key] = "COMPLETED"
                        manifest["artifact_files"][key] = paths
                        continue
                try:
                    row, kv_rows = _run_combo(
                        run_id=run_id,
                        task=task,
                        method=method,
                        policy_name=policy_name,
                        policy_params=policy_params[policy_name],
                        prompt_items=prompt_items_by_method[method],
                        reference=reference,
                        model=model,
                        debug_samples=debug_samples,
                        paths=paths,
                        logger=logger,
                    )
                    all_rows.append(row)
                    all_kv_rows.extend(kv_rows)
                    manifest["status_per_task_method_policy"][key] = "COMPLETED"
                    manifest["artifact_files"][key] = paths
                except Exception as exc:
                    logger.log(f"FAILED {key}: {type(exc).__name__}: {exc}")
                    manifest["status_per_task_method_policy"][key] = "FAILED"
                    manifest["failure_records"][key] = paths["failure"]
                    manifest["artifact_files"][key] = paths
                    _release_cuda_cache()
                write_json(manifest_path, manifest)
        task_rows = [row for row in all_rows if row.get("task") == task]
        write_csv(os.path.join(task_dir, "metrics.csv"), task_rows, RAW_METRIC_FIELDS)

    apply_debug_summary(all_rows, all_kv_rows, dict(cfg.get("kv") or {}))
    _apply_final_metrics(all_rows, reference, float(cfg.get("full_kv_score_tolerance", 0.0001)))
    for row in all_rows:
        metrics_path = os.path.join(row["output_dir"], "metrics.json")
        write_json(metrics_path, row)
    for task in selected_tasks:
        task_rows = [row for row in all_rows if row.get("task") == task]
        write_csv(os.path.join(run_root, task, "metrics.csv"), task_rows, RAW_METRIC_FIELDS)
        write_csv(os.path.join(run_root, task, "summary.csv"), task_rows, RAW_METRIC_FIELDS)
    write_csv(os.path.join(run_root, "metrics.csv"), all_rows, RAW_METRIC_FIELDS)
    write_csv(os.path.join(run_root, "summary.csv"), all_rows, RAW_METRIC_FIELDS)
    table_paths = _write_tables(run_root, all_rows)
    manifest["table_paths"] = table_paths
    manifest["num_metric_rows"] = len(all_rows)
    manifest["status"] = "COMPLETED_PENDING_CHECK"
    write_json(manifest_path, manifest)

    from scripts.check_kv_robustness_pilot_v2 import evaluate, write_report

    report = evaluate(run_root)
    write_report(run_root, report)
    manifest["kv_reproducibility_check_status"] = report.get("status")
    manifest["check_report_path"] = os.path.join(run_root, "kv_reproducibility_check.json")
    manifest["check_report_md_path"] = os.path.join(run_root, "kv_reproducibility_check.md")
    manifest["status"] = "COMPLETED" if report.get("status") in {"PASS", "PARTIAL"} else "COMPLETED_WITH_CHECK_FAILURES"
    write_json(manifest_path, manifest)
    write_json(os.path.join(run_root, "run_status.json"), {
        "run_id": run_id,
        "status": manifest["status"],
        "output_dir": run_root,
        "reference_output_dir": reference["root"],
        "tasks": selected_tasks,
        "prompt_methods": REQUIRED_METHODS,
        "kv_policies": REQUIRED_POLICIES,
        "num_rows": len(all_rows),
        "preflight_status": preflight["status"],
        "kv_reproducibility_status": report.get("status"),
        "manifest": manifest_path,
    })
    print(f"kv_robustness_pilot_v2_output={run_root}")
    if report.get("status") == "FAIL":
        raise SystemExit("KV robustness pilot check failed; see kv_reproducibility_check.md")


if __name__ == "__main__":
    main()

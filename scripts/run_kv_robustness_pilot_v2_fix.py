"""Repair the KV robustness v2 pilot without rerunning valid 4408 artifacts."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import traceback
from collections import Counter, defaultdict
from datetime import datetime
from statistics import mean
from typing import Dict, List, Tuple

from scripts import check_kv_robustness_pilot_v2 as core_checker
from scripts import run_kv_robustness_pilot_v2 as base
from scripts import run_proper_prompt_baselines_fullkv_sanity as fullkv_base
from src.models.hf_lm_wrapper import HFLMWrapper
from src.prompt_baselines.prompt_baseline_registry import resolve_prompt_method
from src.utils.io import ensure_dir, read_json, read_jsonl, read_yaml, timestamp_id, write_csv, write_json
from src.utils.logging import Logger
from src.utils.seed import set_seed


LEGACY_POLICIES = ("full_kv", "streamingllm_approx")
EAGER_BACKEND = "eager"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Reuse 4408 full_kv and streaming results, then rerun eager calibration and h2o_shared."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--run_id", default=None)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def _as_float(value):
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_bool(value, default=False):
    if value is None:
        return default
    try:
        return core_checker.parse_bool(value)
    except ValueError:
        return default


def _artifact_missing(paths: dict) -> List[str]:
    required = ("predictions", "generation_stats", "kv_stats", "debug_prompts", "metrics")
    return [name for name in required if not paths.get(name) or not os.path.exists(paths[name])]


def _load_legacy(legacy_root: str, selected_tasks: List[str]) -> Tuple[dict, List[dict], List[dict], List[str]]:
    manifest_path = os.path.join(legacy_root, "run_manifest.json")
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Missing legacy run manifest: {manifest_path}")
    manifest = read_json(manifest_path)
    rows: List[dict] = []
    kv_rows: List[dict] = []
    failures: List[str] = []
    artifacts = manifest.get("artifact_files") or {}
    statuses = manifest.get("status_per_task_method_policy") or {}
    for task in selected_tasks:
        for method in base.REQUIRED_METHODS:
            for policy in LEGACY_POLICIES:
                key = f"{task}__{method}__{policy}"
                paths = artifacts.get(key) or {}
                missing = _artifact_missing(paths)
                if missing:
                    failures.append(f"{key}: missing {', '.join(missing)}")
                    continue
                if statuses.get(key) != "COMPLETED":
                    failures.append(f"{key}: status={statuses.get(key)!r}")
                    continue
                metric = read_json(paths["metrics"])
                metric["output_dir"] = paths["output_dir"]
                metric["legacy_source_output_dir"] = legacy_root
                metric["legacy_compression_status"] = metric.get("compression_status", "")
                rows.append(metric)
                kv_rows.extend(read_jsonl(paths["kv_stats"]))
    return manifest, rows, kv_rows, failures


def _write_preflight(run_root: str, preflight: dict) -> None:
    write_json(os.path.join(run_root, "preflight_check.json"), preflight)


def _write_markdown(path: str, title: str, status: str, lines: List[str]) -> None:
    output = [f"# {title}", "", f"status: {status}", ""]
    output.extend(lines)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(output) + "\n")


def _legacy_reports(run_root: str, legacy_root: str, legacy_check: dict, non_h2o_failures: List[dict]) -> None:
    h2o_failures = [
        item for item in legacy_check.get("failed_items", [])
        if "h2o_shared" in str(item.get("name", "")).lower()
    ]
    report = {
        "legacy_output_dir": legacy_root,
        "legacy_checker_status_after_bool_fix": legacy_check.get("status"),
        "non_h2o_failures": non_h2o_failures,
        "legacy_h2o_shared_status": "INVALID",
        "legacy_h2o_shared_reason": (
            "SDPA did not provide usable attention statistics, so the old h2o_shared "
            "selection could fall back to all-zero tie-breaking."
        ),
        "bool_parser_fix_applied": True,
        "legacy_h2o_checker_failures": h2o_failures,
    }
    write_json(os.path.join(run_root, "checker_fix_report.json"), report)
    lines = [
        "The legacy checker is re-evaluated without writing to the old output directory.",
        f"- legacy checker status after bool parsing: {legacy_check.get('status')}",
        f"- non-H2O failures: {len(non_h2o_failures)}",
        "- CSV strings such as False are parsed explicitly instead of with bool(value).",
        "- Legacy h2o_shared is intentionally invalidated and is not merged into this repaired pilot.",
    ]
    _write_markdown(os.path.join(run_root, "checker_fix_report.md"), "Checker Fix Report", "PASS" if not non_h2o_failures else "FAIL", lines)


def _streaming_report(run_root: str, rows: List[dict]) -> None:
    streaming = [row for row in rows if row.get("kv_policy") == "streamingllm_approx"]
    legacy_debug_required = [
        row for row in streaming if row.get("legacy_compression_status") == "DEBUG_REQUIRED"
    ]
    normalized = [
        row for row in legacy_debug_required if row.get("compression_status") != "DEBUG_REQUIRED"
    ]
    report = {
        "status": "PASS",
        "streaming_rows": len(streaming),
        "legacy_debug_required_rows": len(legacy_debug_required),
        "normalized_from_tail_char_heuristic": len(normalized),
        "tail_retention_pass_rate_values": sorted(
            {_as_float(row.get("tail_retention_pass_rate")) for row in streaming if _as_float(row.get("tail_retention_pass_rate")) is not None}
        ),
        "rule": (
            "Token-level retained indices and tail_retention_pass_rate take precedence over "
            "the old last-800-character instruction-tail heuristic."
        ),
    }
    write_json(os.path.join(run_root, "streamingllm_check_fix_report.json"), report)
    lines = [
        "StreamingLLM status is determined from retained-token statistics, not prompt character suffixes.",
        f"- streaming rows: {len(streaming)}",
        f"- legacy DEBUG_REQUIRED rows: {len(legacy_debug_required)}",
        f"- normalized rows: {len(normalized)}",
        "- Missing token-level retention statistics are WARN, not FAIL.",
    ]
    _write_markdown(os.path.join(run_root, "streamingllm_check_fix_report.md"), "StreamingLLM Check Fix", "PASS", lines)


def _verify_prompt_hashes(items: List[dict], legacy_paths: dict, key: str) -> None:
    predictions = read_jsonl(legacy_paths["predictions"])
    expected = [str(row.get("prompt_sha256", "")) for row in predictions]
    actual = [str(item.get("prompt_sha256", "")) for item in items]
    if expected != actual:
        raise ValueError(f"Frozen prompt hash mismatch for {key}")


def _run_or_resume(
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
    resume: bool,
):
    if resume:
        row = base._load_resume_row(paths)
        if row is not None:
            return row, read_jsonl(paths["kv_stats"])
    return base._run_combo(
        run_id=run_id,
        task=task,
        method=method,
        policy_name=policy_name,
        policy_params=policy_params,
        prompt_items=prompt_items,
        reference=reference,
        model=model,
        debug_samples=debug_samples,
        paths=paths,
        logger=logger,
    )


def _calibration_report(rows: List[dict], tolerance: float) -> dict:
    entries = []
    for row in rows:
        score = _as_float(row.get("main_score"))
        reference = _as_float(row.get("full_kv_reference_score"))
        match_rate = _as_float(row.get("full_kv_prediction_match_rate"))
        aligned = (
            row.get("full_kv_alignment_status") == "PASS"
            and score is not None
            and reference is not None
            and abs(score - reference) <= tolerance
            and match_rate == 1.0
        )
        entries.append({
            "task": row.get("task"),
            "prompt_method": row.get("prompt_method"),
            "score": score,
            "reference_score": reference,
            "delta": _as_float(row.get("full_kv_reproduction_delta")),
            "prediction_match_rate": match_rate,
            "status": "PASS" if aligned else "FAIL",
            "metrics_path": os.path.join(row.get("output_dir", ""), "metrics.json"),
        })
    return {
        "status": "PASS" if len(entries) == 30 and all(item["status"] == "PASS" for item in entries) else "FAIL",
        "backend": EAGER_BACKEND,
        "expected_combinations": 30,
        "observed_combinations": len(entries),
        "entries": entries,
    }


def _validate_h2o_combo(task: str, method: str, rows: List[dict], budget: int) -> dict:
    failures = []
    for row in rows:
        short = _parse_bool(row.get("short_sequence_exception"))
        if str(row.get("attn_backend", "")).lower() != EAGER_BACKEND:
            failures.append("attn_backend")
        if not _parse_bool(row.get("has_attention_stats")):
            failures.append("has_attention_stats")
        if not _parse_bool(row.get("valid_attention_stats")):
            failures.append("valid_attention_stats")
        if int(row.get("num_attention_layers") or 0) <= 0:
            failures.append("num_attention_layers")
        if not row.get("attention_shape_summary"):
            failures.append("attention_shape_summary")
        nonzero = _as_float(row.get("heavy_score_nonzero_rate"))
        score_std = _as_float(row.get("heavy_score_std"))
        if not short and (nonzero is None or nonzero <= 0.0):
            failures.append("heavy_score_nonzero_rate")
        if not short and (score_std is None or score_std <= 0.0):
            failures.append("heavy_score_std")
        retained = _as_float(row.get("retained_kv_len"))
        original = _as_float(row.get("original_kv_len"))
        if retained is None or (original is not None and original > budget and retained > budget):
            failures.append("retained_kv_len")
    return {
        "task": task,
        "prompt_method": method,
        "kv_policy": "h2o_shared",
        "sample_count": len(rows),
        "status": "PASS" if len(rows) == 500 and not failures else "FAIL",
        "failed_fields": sorted(set(failures)),
    }


def _h2o_validation_report(
    run_root: str,
    combo_rows: Dict[Tuple[str, str], List[dict]],
    selected_tasks: List[str],
    budget: int,
) -> dict:
    entries = []
    for task in selected_tasks:
        for method in base.REQUIRED_METHODS:
            entries.append(_validate_h2o_combo(task, method, combo_rows.get((task, method), []), budget))
    report = {
        "status": "PASS" if len(entries) == 30 and all(item["status"] == "PASS" for item in entries) else "FAIL",
        "backend": EAGER_BACKEND,
        "expected_combinations": 30,
        "entries": entries,
    }
    write_json(os.path.join(run_root, "h2o_attention_validation.json"), report)
    lines = [
        "H2O-style shared results are accepted only with eager attention output.",
        f"- combinations: {len(entries)}/30",
        f"- failed combinations: {sum(item['status'] == 'FAIL' for item in entries)}",
        "- Validation requires non-empty attention tensors, nonzero score variation for non-trivial sequences, and budget-constrained retained KV.",
    ]
    _write_markdown(os.path.join(run_root, "h2o_attention_validation.md"), "H2O Attention Validation", report["status"], lines)
    return report


def _apply_retention_summary(rows: List[dict], kv_rows: List[dict], kv_cfg: dict) -> None:
    grouped: Dict[Tuple[str, str, str], List[dict]] = defaultdict(list)
    for row in kv_rows:
        grouped[(row.get("task"), row.get("prompt_method"), row.get("kv_method"))].append(row)
    budget = int((kv_cfg or {}).get("kv_budget", 0) or 0)
    for metric_row in rows:
        key = (metric_row.get("task"), metric_row.get("prompt_method"), metric_row.get("kv_policy"))
        stats = grouped.get(key, [])
        compressed = [
            item for item in stats
            if int(item.get("retained_kv_len") or 0) < int(item.get("original_kv_len") or 0)
        ]
        trigger_rate = len(compressed) / len(stats) if stats else 0.0
        tail_values = [
            _parse_bool(item.get("tail_retention_pass", item.get("retains_prompt_tail")))
            for item in stats
            if item.get("tail_retention_pass", item.get("retains_prompt_tail")) is not None
        ]
        tail_rate = sum(tail_values) / len(tail_values) if tail_values else None
        sink_values = [
            _parse_bool(item.get("sink_retention_pass"))
            if item.get("sink_retention_pass") is not None
            else all(index in set(item.get("retained_token_indices_preview") or []) for index in range(int((kv_cfg or {}).get("sink_size", 0) or 0)))
            for item in stats
        ]
        recent_values = [
            _parse_bool(item.get("recent_retention_pass", item.get("tail_retention_pass", item.get("retains_prompt_tail"))))
            for item in stats
            if item.get("recent_retention_pass", item.get("tail_retention_pass", item.get("retains_prompt_tail"))) is not None
        ]
        sink_rate = sum(sink_values) / len(sink_values) if sink_values else None
        recent_rate = sum(recent_values) / len(recent_values) if recent_values else None
        original_values = [_as_float(item.get("original_kv_len")) for item in stats]
        retained_values = [_as_float(item.get("retained_kv_len")) for item in stats]
        original_values = [value for value in original_values if value is not None]
        retained_values = [value for value in retained_values if value is not None]
        avg_original = round(mean(original_values), 4) if original_values else None
        avg_retained = round(mean(retained_values), 4) if retained_values else None
        metric_row["avg_original_prompt_kv_len"] = avg_original
        metric_row["avg_retained_kv_len"] = avg_retained
        metric_row["compression_trigger_rate"] = round(trigger_rate, 4)
        metric_row["tail_retention_pass_rate"] = round(tail_rate, 4) if tail_rate is not None else ""
        metric_row["sink_retention_pass_rate"] = round(sink_rate, 4) if sink_rate is not None else ""
        metric_row["recent_retention_pass_rate"] = round(recent_rate, 4) if recent_rate is not None else ""
        metric_row["compression_triggered"] = trigger_rate >= 0.8
        metric_row["avg_compression_ratio"] = (
            round(avg_retained / avg_original, 6) if avg_original not in (None, 0.0) and avg_retained is not None else ""
        )
        metric_row["avg_retention_drop_tokens"] = (
            round(avg_original - avg_retained, 4) if avg_original is not None and avg_retained is not None else ""
        )
        policy = metric_row.get("kv_policy")
        if policy == "full_kv":
            status = "FULL_KV_REFERENCE"
        elif policy == "streamingllm_approx":
            if avg_original is not None and budget and avg_original <= budget and trigger_rate < 0.05:
                status = "NO_COMPRESSION_TRIGGERED_SHORT_PROMPT"
            elif tail_rate is None:
                status = "WARN_MISSING_TOKEN_LEVEL_RETENTION_STATS"
            elif sink_rate is None or recent_rate is None:
                status = "WARN_MISSING_TOKEN_LEVEL_RETENTION_STATS"
            elif tail_rate < 1.0 or sink_rate < 1.0 or recent_rate < 1.0:
                status = "DEBUG_REQUIRED"
            elif trigger_rate >= 0.8:
                status = "COMPRESSED"
            elif trigger_rate > 0.0:
                status = "PARTIAL_COMPRESSION"
            else:
                status = "NO_COMPRESSION_TRIGGERED"
        else:
            status = "COMPRESSED" if trigger_rate >= 0.8 else "PARTIAL_COMPRESSION" if trigger_rate > 0.0 else "NO_COMPRESSION_TRIGGERED"
        metric_row["compression_status"] = status
        metric_row["debug_required"] = status == "DEBUG_REQUIRED"


def _append_check(report: dict, name: str, ok: bool, note: str = "") -> None:
    report.setdefault("checks", []).append({"name": name, "status": "PASS" if ok else "FAIL", "note": note})


def _finalize_check(run_root: str, calibration: dict, h2o_validation: dict) -> dict:
    report = core_checker.evaluate(run_root)
    manifest = read_json(os.path.join(run_root, "run_manifest.json"))
    legacy = manifest.get("legacy_h2o_shared") or {}
    _append_check(
        report,
        "legacy_h2o_shared_invalid_not_reused",
        legacy.get("status") == "INVALID" and not legacy.get("merged_into_repaired_pilot"),
    )
    _append_check(
        report,
        "eager_full_kv_calibration_aligns_with_frozen_reference",
        calibration.get("status") == "PASS",
        f"status={calibration.get('status')}",
    )
    _append_check(
        report,
        "h2o_shared_eager_attention_validation",
        h2o_validation.get("status") == "PASS",
        f"status={h2o_validation.get('status')}",
    )
    failed = [item for item in report.get("checks", []) if item.get("status") == "FAIL"]
    report["failed_items"] = failed
    report["status"] = "PASS" if not failed else "FAIL"
    report["suggested_fix"] = [] if not failed else [
        "Inspect the failed calibration or h2o attention validation artifact before interpreting H2O-style drops."
    ]
    core_checker.write_report(run_root, report)
    return report


def main(argv=None):
    args = parse_args(argv)
    cfg = read_yaml(args.config)
    selected_tasks = list(base.REQUIRED_TASKS)
    run_id = args.run_id or os.environ.get("RUN_ID") or timestamp_id()
    run_root = os.path.abspath(f"{cfg.get('output_root')}_{run_id}")
    legacy_root = os.path.abspath(str(cfg.get("legacy_pilot_output_dir", "")))
    expected_count = int(cfg.get("max_samples", 0) or 0)
    if expected_count != 500:
        raise SystemExit("The repaired pilot is locked to the frozen 500-sample v2 reference.")

    reference = base._load_reference(str(cfg.get("reference_output_dir", "")), selected_tasks, expected_count)
    locked_samples = {}
    locked_rows = {}
    profile_maps = {}
    profile_checks = {}
    for task in selected_tasks:
        samples, sample_rows = base._load_locked_samples(cfg, reference, task)
        locked_samples[task] = samples
        locked_rows[task] = sample_rows
        profiles, checks = base._load_profile_caches(cfg, reference, task, samples)
        profile_maps[task] = profiles
        profile_checks[task] = checks

    legacy_manifest, legacy_rows, legacy_kv_rows, legacy_failures = _load_legacy(legacy_root, selected_tasks)
    legacy_check = core_checker.evaluate(legacy_root)
    non_h2o_failures = [
        item for item in legacy_check.get("failed_items", [])
        if "h2o_shared" not in str(item.get("name", "")).lower()
    ]

    preflight = base._preflight(cfg, selected_tasks, reference, locked_rows, profile_checks)
    preflight["checks"].append({
        "name": "legacy_full_kv_and_streaming_artifacts_reusable",
        "status": "PASS" if not legacy_failures else "FAIL",
        "note": "; ".join(legacy_failures[:4]),
    })
    preflight["checks"].append({
        "name": "legacy_checker_has_no_non_h2o_failures_after_bool_fix",
        "status": "PASS" if not non_h2o_failures else "FAIL",
        "note": str(len(non_h2o_failures)),
    })
    preflight["status"] = "PASS" if all(item["status"] == "PASS" for item in preflight["checks"]) else "FAIL"
    preflight["failed_items"] = [item for item in preflight["checks"] if item["status"] == "FAIL"]

    ensure_dir(run_root)
    shutil.copyfile(os.path.abspath(args.config), os.path.join(run_root, "config.yaml"))
    _write_preflight(run_root, preflight)
    _legacy_reports(run_root, legacy_root, legacy_check, non_h2o_failures)

    policy_params = base._policy_parameters(cfg)
    policy_params["h2o_shared"]["attn_backend"] = EAGER_BACKEND
    policy_params["h2o_shared"]["requires_attention_statistics"] = True
    policy_params["full_kv"]["eager_calibration_backend"] = EAGER_BACKEND
    manifest_path = os.path.join(run_root, "run_manifest.json")
    if args.resume and os.path.exists(manifest_path):
        manifest = read_json(manifest_path)
        manifest["status"] = "RUNNING"
        manifest["resume"] = True
    else:
        manifest = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "run_id": run_id,
            "run_type": "kv_robustness_pilot_v2_fix",
            "config_path": os.path.abspath(args.config),
            "output_dir": run_root,
            "reference_output_dir": reference["root"],
            "legacy_output_dir": legacy_root,
            "legacy_job_id": str(cfg.get("legacy_job_id", "")),
            "selected_task_list": selected_tasks,
            "required_task_list": list(base.REQUIRED_TASKS),
            "full_matrix_scope": True,
            "method_list": list(base.REQUIRED_METHODS),
            "kv_policy_list": list(base.REQUIRED_POLICIES),
            "model_path": cfg.get("model"),
            "model_generation_config": {
                "frozen_prompt_backend": cfg.get("attn_implementation"),
                "eager_calibration_and_h2o_backend": cfg.get("eager_attn_implementation"),
                "max_new_tokens": cfg.get("max_new_tokens"),
                "temperature": cfg.get("temperature"),
                "do_sample": cfg.get("do_sample"),
            },
            "sample_limit": expected_count,
            "split": cfg.get("split"),
            "split_type": cfg.get("split_type"),
            "policy_configs": policy_params,
            "method_definitions": base.METHOD_DEFINITIONS,
            "policy_approximation_notes": base.POLICY_NOTES,
            "window_kv_included": False,
            "strict_policy_reimplementation_attempted": False,
            "profile_generation_called": False,
            "status": "RUNNING",
            "resume": bool(args.resume),
            "slurm_job_ids": [os.environ.get("SLURM_JOB_ID", "")] if os.environ.get("SLURM_JOB_ID") else [],
            "status_per_task_method_policy": {},
            "failure_records": {},
            "sample_manifests": {},
            "profile_cache_reuse": profile_checks,
            "artifact_files": {},
            "table_paths": {},
            "legacy_h2o_shared": {
                "status": "INVALID",
                "merged_into_repaired_pilot": False,
                "source_output_dir": legacy_root,
                "reason": "SDPA did not provide usable attention statistics in job 4408.",
            },
            "reuse_sources": {},
            "eager_full_kv_calibration": {},
        }

    for task in selected_tasks:
        sample_path = os.path.join(ensure_dir(os.path.join(run_root, "sample_manifests")), f"{task}.json")
        write_json(sample_path, {
            "task": task,
            "reference_output_dir": reference["root"],
            "reference_prediction_paths": {
                method: reference["prediction_paths"][(task, method)] for method in base.REQUIRED_METHODS
            },
            "sample_count": len(locked_rows[task]),
            "sample_ids_sha256": base._sha256(locked_rows[task]),
            "samples": locked_rows[task],
        })
        manifest["sample_manifests"][task] = sample_path

    legacy_artifacts = legacy_manifest.get("artifact_files") or {}
    for task in selected_tasks:
        for method in base.REQUIRED_METHODS:
            for policy in LEGACY_POLICIES:
                key = f"{task}__{method}__{policy}"
                manifest["artifact_files"][key] = legacy_artifacts[key]
                manifest["status_per_task_method_policy"][key] = "COMPLETED"
                manifest["reuse_sources"][key] = {
                    "source_output_dir": legacy_root,
                    "source_job_id": str(cfg.get("legacy_job_id", "")),
                    "reused": True,
                }

    manifest["reference_manifest_path"] = reference["manifest_path"]
    manifest["reference_check_path"] = reference["check_path"]
    manifest["preflight_check_path"] = os.path.join(run_root, "preflight_check.json")
    manifest["checker_fix_report_path"] = os.path.join(run_root, "checker_fix_report.json")
    manifest["streamingllm_check_fix_report_path"] = os.path.join(run_root, "streamingllm_check_fix_report.json")
    manifest["h2o_attention_validation_path"] = os.path.join(run_root, "h2o_attention_validation.json")
    manifest["eager_full_kv_calibration_path"] = os.path.join(run_root, "eager_full_kv_calibration.json")
    write_json(manifest_path, manifest)

    if preflight["status"] != "PASS":
        failure = {
            "status": "FAIL",
            "scope": "full_matrix",
            "checks": preflight["checks"],
            "failed_items": preflight["failed_items"],
            "suggested_fix": ["Repair legacy reuse or frozen-reference alignment before rerunning H2O."],
        }
        core_checker.write_report(run_root, failure)
        manifest["status"] = "FAILED_PREFLIGHT"
        manifest["kv_reproducibility_check_status"] = "FAIL"
        write_json(manifest_path, manifest)
        raise SystemExit("KV robustness v2 repair preflight failed")

    set_seed(int(cfg.get("seed", 42) or 42))
    logger = Logger(os.path.join(run_root, "logs.txt"))
    eager_model_cfg = fullkv_base._as_model_cfg(cfg)
    eager_model_cfg["attn_implementation"] = str(cfg.get("eager_attn_implementation", EAGER_BACKEND))
    model = HFLMWrapper(eager_model_cfg)
    if model.attn_backend != EAGER_BACKEND:
        raise RuntimeError(f"Eager calibration requested but model backend is {model.attn_backend!r}")

    specs = {
        spec.display_name: spec
        for spec in [resolve_prompt_method(method, cfg) for method in base.REQUIRED_METHODS]
    }
    debug_samples = int(cfg.get("debug_samples_per_method", 10) or 10)
    calibration_root = ensure_dir(os.path.join(run_root, "eager_full_kv_calibration"))
    calibration_rows: List[dict] = []
    h2o_rows: List[dict] = []
    h2o_kv_by_combo: Dict[Tuple[str, str], List[dict]] = {}
    all_kv_rows = list(legacy_kv_rows)

    for task in selected_tasks:
        prompt_items_by_method = {}
        for method in base.REQUIRED_METHODS:
            items = base._build_prompt_items(
                cfg, task, method, specs[method], locked_samples[task], profile_maps[task].get(method, {}), model
            )
            legacy_key = f"{task}__{method}__full_kv"
            _verify_prompt_hashes(items, legacy_artifacts[legacy_key], legacy_key)
            prompt_items_by_method[method] = items

        for method in base.REQUIRED_METHODS:
            calibration_paths = base._artifact_paths(calibration_root, task, method, "full_kv")
            calibration_key = f"{task}__{method}__full_kv_eager_calibration"
            try:
                row, _ = _run_or_resume(
                    run_id=run_id,
                    task=task,
                    method=method,
                    policy_name="full_kv",
                    policy_params=policy_params["full_kv"],
                    prompt_items=prompt_items_by_method[method],
                    reference=reference,
                    model=model,
                    debug_samples=debug_samples,
                    paths=calibration_paths,
                    logger=logger,
                    resume=args.resume,
                )
                calibration_rows.append(row)
                manifest["eager_full_kv_calibration"][calibration_key] = calibration_paths
            except Exception as exc:
                logger.log(f"FAILED {calibration_key}: {type(exc).__name__}: {exc}")
                manifest["failure_records"][calibration_key] = calibration_paths.get("failure")
                manifest["eager_full_kv_calibration"][calibration_key] = calibration_paths
                write_json(manifest_path, manifest)

        for method in base.REQUIRED_METHODS:
            key = f"{task}__{method}__h2o_shared"
            paths = base._artifact_paths(run_root, task, method, "h2o_shared")
            try:
                row, kv_rows = _run_or_resume(
                    run_id=run_id,
                    task=task,
                    method=method,
                    policy_name="h2o_shared",
                    policy_params=policy_params["h2o_shared"],
                    prompt_items=prompt_items_by_method[method],
                    reference=reference,
                    model=model,
                    debug_samples=debug_samples,
                    paths=paths,
                    logger=logger,
                    resume=args.resume,
                )
                h2o_rows.append(row)
                h2o_kv_by_combo[(task, method)] = kv_rows
                all_kv_rows.extend(kv_rows)
                manifest["status_per_task_method_policy"][key] = "COMPLETED"
                manifest["artifact_files"][key] = paths
                manifest["reuse_sources"][key] = {
                    "source_output_dir": run_root,
                    "source_job_id": os.environ.get("SLURM_JOB_ID", ""),
                    "reused": False,
                    "attn_backend": EAGER_BACKEND,
                }
            except Exception as exc:
                logger.log(f"FAILED {key}: {type(exc).__name__}: {exc}")
                manifest["status_per_task_method_policy"][key] = "FAILED"
                manifest["failure_records"][key] = paths.get("failure")
                manifest["artifact_files"][key] = paths
            write_json(manifest_path, manifest)

    if calibration_rows:
        base._apply_final_metrics(calibration_rows, reference, float(cfg.get("full_kv_score_tolerance", 0.0001)))
        for row in calibration_rows:
            write_json(os.path.join(row["output_dir"], "metrics.json"), row)
    calibration = _calibration_report(calibration_rows, float(cfg.get("full_kv_score_tolerance", 0.0001)))
    write_json(os.path.join(run_root, "eager_full_kv_calibration.json"), calibration)
    write_csv(
        os.path.join(run_root, "eager_full_kv_calibration.csv"),
        calibration["entries"],
        ["task", "prompt_method", "score", "reference_score", "delta", "prediction_match_rate", "status", "metrics_path"],
    )
    _write_markdown(
        os.path.join(run_root, "eager_full_kv_calibration.md"),
        "Eager FullKV Calibration",
        calibration["status"],
        [
            "The eager backend must reproduce frozen v2 full_kv before H2O-style drops are accepted.",
            f"- combinations: {calibration['observed_combinations']}/30",
            f"- backend: {EAGER_BACKEND}",
        ],
    )

    h2o_validation = _h2o_validation_report(
        run_root,
        h2o_kv_by_combo,
        selected_tasks,
        int(policy_params["h2o_shared"]["kv_budget"]),
    )

    merged_rows = list(legacy_rows) + list(h2o_rows)
    _apply_retention_summary(merged_rows, all_kv_rows, dict(cfg.get("kv") or {}))
    base._apply_final_metrics(merged_rows, reference, float(cfg.get("full_kv_score_tolerance", 0.0001)))
    h2o_comparable = calibration["status"] == "PASS" and h2o_validation["status"] == "PASS"
    for row in merged_rows:
        if row.get("kv_policy") == "h2o_shared":
            if h2o_comparable:
                row["h2o_shared_eager_comparability"] = "PASS"
                row["notes"] = f"{row.get('notes', '')} Eager full_kv calibration and H2O attention validation passed."
            else:
                row["h2o_shared_eager_comparability"] = "FAIL"
                row["compression_drop"] = ""
                row["relative_drop"] = ""
                row["needs_manual_inspection"] = False
                row["compression_status"] = "H2O_SHARED_EAGER_NOT_COMPARABLE_TO_FROZEN_REFERENCE"
                row["notes"] = (
                    f"{row.get('notes', '')} h2o_shared_eager_not_comparable_to_frozen_reference; "
                    "do not interpret this H2O-style result."
                )
        elif row.get("kv_policy") == "streamingllm_approx" and row.get("compression_status") == "DEBUG_REQUIRED":
            row["notes"] = f"{row.get('notes', '')} DEBUG_REQUIRED reflects a true token-retention invariant failure."
        elif row.get("kv_policy") == "streamingllm_approx":
            row["notes"] = f"{row.get('notes', '')} Tail status uses retained-token statistics, not the old character suffix heuristic."

    _streaming_report(run_root, merged_rows)
    for row in merged_rows:
        metrics_path = os.path.join(row.get("output_dir", ""), "metrics.json")
        if row.get("kv_policy") == "h2o_shared":
            write_json(metrics_path, row)
    write_csv(os.path.join(run_root, "metrics.csv"), merged_rows, base.RAW_METRIC_FIELDS)
    write_csv(os.path.join(run_root, "summary.csv"), merged_rows, base.RAW_METRIC_FIELDS)
    for task in selected_tasks:
        task_rows = [row for row in merged_rows if row.get("task") == task]
        write_csv(os.path.join(run_root, task, "metrics.csv"), task_rows, base.RAW_METRIC_FIELDS)
        write_csv(os.path.join(run_root, task, "summary.csv"), task_rows, base.RAW_METRIC_FIELDS)

    table_paths = base._write_tables(run_root, merged_rows)
    manifest["table_paths"] = table_paths
    manifest["num_metric_rows"] = len(merged_rows)
    manifest["eager_full_kv_calibration_status"] = calibration["status"]
    manifest["h2o_attention_validation_status"] = h2o_validation["status"]
    manifest["status"] = "COMPLETED_PENDING_CHECK"
    write_json(manifest_path, manifest)

    report = _finalize_check(run_root, calibration, h2o_validation)
    manifest["kv_reproducibility_check_status"] = report["status"]
    manifest["check_report_path"] = os.path.join(run_root, "kv_reproducibility_check.json")
    manifest["check_report_md_path"] = os.path.join(run_root, "kv_reproducibility_check.md")
    manifest["status"] = "COMPLETED" if report["status"] == "PASS" else "COMPLETED_WITH_CHECK_FAILURES"
    write_json(manifest_path, manifest)
    write_json(os.path.join(run_root, "run_status.json"), {
        "run_id": run_id,
        "status": manifest["status"],
        "output_dir": run_root,
        "reference_output_dir": reference["root"],
        "legacy_output_dir": legacy_root,
        "tasks": selected_tasks,
        "prompt_methods": base.REQUIRED_METHODS,
        "kv_policies": base.REQUIRED_POLICIES,
        "num_rows": len(merged_rows),
        "preflight_status": preflight["status"],
        "kv_reproducibility_status": report["status"],
        "manifest": manifest_path,
    })
    print(f"kv_robustness_pilot_v2_fix_output={run_root}")
    if report["status"] != "PASS":
        raise SystemExit("KV robustness v2 repair check failed; see kv_reproducibility_check.md")


if __name__ == "__main__":
    main()

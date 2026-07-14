"""Run PROPER-style prompt baseline full_kv main v2.

This v2 stage replaces the old PAG column with two explicit methods:
majority_profile_pag (weak majority-prior ablation) and proper_style_pag
(rich LLM profile + top-1 retrieval). It intentionally uses only FullKVPolicy
and does not call KV compression policy builders.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import shutil
import subprocess
from collections import Counter
from datetime import datetime
from statistics import mean
from typing import Dict, Iterable, List, Optional

from scripts import run_proper_prompt_baselines_fullkv_sanity as base
from src.data.lamp_loader import LAMP2_CATEGORIES, load_lamp_samples, normalize_task, task_type
from src.evaluation.metrics import main_metric, metric_direction, parse_prediction
from src.kv.full_kv import FullKVPolicy
from src.models.hf_lm_wrapper import HFLMWrapper
from src.prompt_baselines.debug_utils import write_profile_cache_summary
from src.prompt_baselines.profile_generation import generate_profiles
from src.prompt_baselines.prompt_baseline_registry import build_prompt, resolve_prompt_method
from src.prompt_baselines.prompt_templates import clean_text, detect_lamp2_label_space, task_instruction
from src.utils.io import ensure_dir, read_json, read_jsonl, read_yaml, timestamp_id, write_csv, write_json, write_jsonl
from src.utils.logging import Logger
from src.utils.seed import set_seed


REQUIRED_TASKS = ["LaMP-1", "LaMP-2", "LaMP-3", "LaMP-4", "LaMP-5", "LaMP-7"]
REQUIRED_METHODS = ["no_profile", "icl_recent", "rag", "majority_profile_pag", "proper_style_pag"]
METRIC_FIELDS = [
    "task", "prompt_method", "kv_method", "main_metric", "metric_direction", "main_score",
    "accuracy", "macro_f1", "rouge_1", "rouge_l", "mae", "rmse", "personalization_gain",
    "compression_drop", "avg_prompt_tokens", "avg_profile_tokens", "avg_history_tokens",
    "avg_retrieved_items", "latency", "tokens_per_second", "peak_memory", "run_id", "output_dir",
]
MAIN_TABLE_FIELDS = [
    "task", "main_metric", "no_profile", "ICL", "RAG", "majority_profile_pag",
    "proper_style_pag", "best_method", "notes",
]
METHOD_TO_COL = {
    "no_profile": "no_profile",
    "icl_recent": "ICL",
    "rag": "RAG",
    "majority_profile_pag": "majority_profile_pag",
    "proper_style_pag": "proper_style_pag",
}
TASK_MAIN_LABELS = {
    "LaMP-1": "Acc ↑",
    "LaMP-2": "Acc ↑",
    "LaMP-3": "MAE ↓",
    "LaMP-4": "R-L ↑",
    "LaMP-5": "R-L ↑",
    "LaMP-7": "R-L ↑",
}
TASK_NOTES = {
    "LaMP-1": "Citation identification; profile/history summarize author historical papers, not citation decisions.",
    "LaMP-2": "Local Article/News Category Classification; not PROPER LaMP-2M movie tagging.",
    "LaMP-3": "MAE is lower-is-better; gain = no_profile_mae - current_mae.",
    "LaMP-4": "News headline generation; main metric ROUGE-L.",
    "LaMP-5": "Scholarly title generation; main metric ROUGE-L.",
    "LaMP-7": "Tweet paraphrasing; not next-tweet generation.",
}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Run PROPER-style full_kv prompt baseline main v2.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--run_id", default=None)
    ap.add_argument("--tasks", default=None, help="Optional comma-separated task override for by-task Slurm runs.")
    ap.add_argument("--max_samples", type=int, default=None, help="Override config max_samples. 0 means full split.")
    ap.add_argument("--resume", action="store_true", help="Skip existing task/method outputs in this run directory.")
    return ap.parse_args(argv)


def _git_commit() -> Optional[str]:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=os.getcwd(), stderr=subprocess.DEVNULL, text=True).strip()
        return out or None
    except Exception:
        return None


def _latest_dir(pattern: str) -> Optional[str]:
    paths = [p for p in glob.glob(pattern) if os.path.isdir(p)]
    return sorted(paths)[-1] if paths else None


def _sample_limit(cfg: dict) -> int:
    return int(cfg.get("max_samples", 0) or 0)


def _avg(rows: List[dict], key: str):
    vals = [r.get(key) for r in rows if r.get(key) not in (None, "")]
    return round(mean(vals), 4) if vals else None


def _plain_token_count(model: HFLMWrapper, text: str) -> int:
    if not text:
        return 0
    return int(len(model.tokenizer(text, add_special_tokens=False).get("input_ids", [])))


def _profile_cache_path(root: str, task: str) -> str:
    return os.path.abspath(os.path.join(root, normalize_task(task), "user_profiles.jsonl"))


def _base_prompt_cfg(cfg: dict, task: str) -> dict:
    keys = [
        "icl_k", "icl_strategy", "rag_k", "retriever", "use_profile_cache", "profile_model",
        "profile_max_new_tokens", "profile_history_tokens", "pag_history_mode", "max_profile_tokens",
        "max_history_tokens", "lamp2_label_space", "proper_style_pag_k", "proper_style_pag_retrieval_k",
        "proper_style_pag_history_tokens", "max_retrieved_history_tokens",
    ]
    out = {k: cfg[k] for k in keys if k in cfg}
    out["seed"] = int(cfg.get("seed", 42) or 42)
    out.setdefault("icl_strategy", "recent")
    out.setdefault("rag_k", 5)
    out.setdefault("retriever", "bm25")
    out.setdefault("proper_style_pag_k", 1)
    out.setdefault("proper_style_pag_retrieval_k", 1)
    out.setdefault("proper_style_pag_history_tokens", 512)
    out.setdefault("lamp2_label_space", "auto")
    out.setdefault("model_path", cfg.get("model") if isinstance(cfg.get("model"), str) else cfg.get("model", {}).get("path"))
    out.setdefault("dtype", cfg.get("dtype", "bfloat16"))
    out.setdefault("device", cfg.get("device", "cuda"))
    out.setdefault("attn_implementation", cfg.get("attn_implementation", "eager"))
    return out


def _method_cfg(cfg: dict, task: str, method: str) -> dict:
    out = _base_prompt_cfg(cfg, task)
    if method == "majority_profile_pag":
        root = cfg.get("majority_profile_cache_root") or "outputs/profile_cache_majority_profile_pag_v2"
        out.update({
            "profile_style": "majority",
            "profile_method": "majority_profile_pag",
            "profile_model": "heuristic",
            "profile_cache_path": _profile_cache_path(str(root), task),
            "pag_history_mode": "truncated",
        })
    elif method == "proper_style_pag":
        root = cfg.get("proper_style_profile_cache_root") or "outputs/profile_cache_proper_style_pag_v2"
        out.update({
            "profile_style": "rich",
            "profile_method": "proper_style_pag",
            "profile_cache_path": _profile_cache_path(str(root), task),
            "pag_history_mode": "empty",
            "proper_style_pag_k": 1,
            "proper_style_pag_retrieval_k": 1,
        })
    return out


def _preflight(cfg: dict) -> dict:
    checks = []

    def add(name: str, ok: bool, note: str = ""):
        checks.append({"name": name, "status": "PASS" if ok else "FAIL", "note": note})

    tasks = [normalize_task(x) for x in cfg.get("tasks", [])]
    methods = list(cfg.get("prompt_methods", []))
    kv_methods = [str(x).lower() for x in cfg.get("kv_methods", [])]
    add("tasks_supported", bool(tasks) and set(tasks).issubset(set(REQUIRED_TASKS)), str(tasks))
    add("contains_required_methods", set(REQUIRED_METHODS).issubset(methods), str(methods))
    add("kv_methods_full_kv_only", kv_methods == ["full_kv"], str(kv_methods))
    add("no_pag_rag", "pag_rag" not in methods, str(methods))
    add("no_compressed_kv_methods", not ({"window_kv", "streamingllm_approx", "h2o_shared"} & set(kv_methods)), str(kv_methods))
    add("proper_style_pag_top1", int(cfg.get("proper_style_pag_k", 1) or 1) == 1, str(cfg.get("proper_style_pag_k", 1)))

    template_dir = cfg.get("template_metric_check_dir") or _latest_dir("outputs/data_audit/lamp_template_metric_check_*")
    template_status = None
    if template_dir and os.path.exists(os.path.join(template_dir, "template_metric_check.json")):
        template_status = read_json(os.path.join(template_dir, "template_metric_check.json")).get("status")
    add("template_metric_check_pass", template_status == "PASS", str(template_dir))

    safeguard_dir = cfg.get("lamp1_safeguard_dir") or _latest_dir("outputs/data_audit/lamp1_history_format_safeguard_*")
    safeguard_status = None
    if safeguard_dir and os.path.exists(os.path.join(safeguard_dir, "lamp1_history_format_safeguard.json")):
        safeguard_status = read_json(os.path.join(safeguard_dir, "lamp1_history_format_safeguard.json")).get("status")
    add("lamp1_safeguard_pass", safeguard_status == "PASS", str(safeguard_dir))

    audit_dir = cfg.get("lamp_schema_audit_dir") or _latest_dir("outputs/data_audit/lamp_schema_audit_*")
    variant = None
    if audit_dir and os.path.exists(os.path.join(audit_dir, "lamp2_variant_audit.json")):
        variant = read_json(os.path.join(audit_dir, "lamp2_variant_audit.json")).get("lamp2_variant_detection", {}).get("detected_variant")
    add("lamp2_local_article_news_variant", variant == "article_or_news_category", str(variant))

    try:
        s2 = load_lamp_samples({
            "task": "LaMP-2", "split": cfg.get("split", "dev"), "split_type": cfg.get("split_type", "user"),
            "data_root": cfg.get("data_root", os.environ.get("DATA_ROOT", "data")), "max_samples": 1,
        })[0]
        instr2 = task_instruction("LaMP-2", s2, {"lamp2_label_space": cfg.get("lamp2_label_space", "auto")})
        add("lamp2_not_movie_prompt", "which tag does this movie" not in instr2.lower() and detect_lamp2_label_space(s2, {"lamp2_label_space": "auto"}) == "news_categories", instr2[:160])
    except Exception as exc:
        add("lamp2_not_movie_prompt", False, repr(exc))

    add("lamp3_main_metric_mae", main_metric(task_type("LaMP-3")) == "mae" and metric_direction("mae") == "lower_is_better")
    try:
        s7 = load_lamp_samples({
            "task": "LaMP-7", "split": cfg.get("split", "dev"), "split_type": cfg.get("split_type", "user"),
            "data_root": cfg.get("data_root", os.environ.get("DATA_ROOT", "data")), "max_samples": 1,
        })[0]
        instr7 = task_instruction("LaMP-7", s7, {})
        add("lamp7_not_next_tweet", "next tweet" not in instr7.lower() and "rewrite" in instr7.lower(), instr7[:160])
    except Exception as exc:
        add("lamp7_not_next_tweet", False, repr(exc))

    return {"status": "PASS" if all(c["status"] == "PASS" for c in checks) else "FAIL", "checks": checks}


def _method_display(method: str) -> str:
    return METHOD_TO_COL.get(method, method)


def _best_method(row_by_method: Dict[str, dict]) -> str:
    scored = []
    for method, row in row_by_method.items():
        val = row.get("main_score")
        if val in (None, ""):
            continue
        scored.append((method, float(val)))
    if not scored:
        return ""
    lower = any(row.get("metric_direction") == "lower_is_better" for row in row_by_method.values())
    best = min(scored, key=lambda x: x[1]) if lower else max(scored, key=lambda x: x[1])
    return _method_display(best[0])


def _render_main_table(rows: List[dict]) -> tuple[List[dict], str]:
    by_task: Dict[str, Dict[str, dict]] = {}
    for row in rows:
        by_task.setdefault(row["task"], {})[row["prompt_method"]] = row
    csv_rows = []
    md = [
        "# PROPER-style Prompt Baseline Full-KV Main Table v2",
        "",
        "| Task | Main Metric | no_profile | ICL | RAG | majority_profile_pag | proper_style_pag | Best Method | Notes |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for task in REQUIRED_TASKS:
        row_by_method = by_task.get(task, {})
        out = {
            "task": base.TASK_LABELS[task],
            "main_metric": TASK_MAIN_LABELS[task],
            "best_method": _best_method(row_by_method),
            "notes": TASK_NOTES[task],
        }
        vals = []
        for method, col in METHOD_TO_COL.items():
            val = row_by_method.get(method, {}).get("main_score")
            out[col] = val
            vals.append("" if val in (None, "") else f"{float(val):.4f}")
        csv_rows.append(out)
        md.append(
            f"| {out['task']} | {out['main_metric']} | {vals[0]} | {vals[1]} | {vals[2]} | {vals[3]} | {vals[4]} | {out['best_method']} | {out['notes']} |"
        )
    return csv_rows, "\n".join(md) + "\n"


def _profile_rows(path: str) -> List[dict]:
    return read_jsonl(path) if path and os.path.exists(path) else []


def _token_count_from_rows(rows: Iterable[dict]) -> List[int]:
    out = []
    for row in rows:
        val = row.get("profile_token_count")
        if val not in (None, ""):
            try:
                out.append(int(float(val)))
                continue
            except Exception:
                pass
        out.append(len(clean_text(row.get("profile", row.get("profile_text", ""))).split()))
    return out


def _is_majority_only(profile: str) -> bool:
    text = clean_text(profile).lower()
    return bool(re.fullmatch(r"most popular (category|tag):\s*[^.:\n]+", text)) or text.startswith("most popular category:")


def _has_distribution(profile: str) -> bool:
    text = clean_text(profile).lower()
    return bool(re.search(r"\b\d+\s*/\s*\d+\b|\b\d+%", text)) or "frequent categories:" in text


def _has_topic_tendency(profile: str) -> bool:
    text = clean_text(profile).lower()
    return any(k in text for k in ["topic", "content", "historical", "tendenc", "style", "rating", "paper", "tweet", "headline", "title"])


def _profile_quality(profile_paths: Dict[str, Dict[str, str]]) -> dict:
    by_task = {}
    checks = []

    def add(name: str, ok: bool, note: str = ""):
        checks.append({"name": name, "status": "PASS" if ok else "FAIL", "note": note})

    for task, paths in profile_paths.items():
        by_method = {}
        for method, path in paths.items():
            rows = _profile_rows(path)
            profiles = [clean_text(r.get("profile", r.get("profile_text", ""))) for r in rows]
            token_counts = _token_count_from_rows(rows)
            counts = Counter(profiles)
            by_method[method] = {
                "path": path,
                "num_profiles": len(rows),
                "empty_profile_count": sum(1 for p in profiles if not p),
                "avg_profile_tokens": round(mean(token_counts), 4) if token_counts else 0,
                "duplicate_ratio": round((max(counts.values()) / max(1, len(profiles))) if profiles else 0.0, 4),
                "majority_label_only_ratio": round(sum(_is_majority_only(p) for p in profiles) / max(1, len(profiles)), 4),
                "has_label_distribution_ratio": round(sum(_has_distribution(p) for p in profiles) / max(1, len(profiles)), 4),
                "has_topic_preference_ratio": round(sum(_has_topic_tendency(p) for p in profiles) / max(1, len(profiles)), 4),
                "examples": profiles[:3],
            }
        majority = by_method.get("majority_profile_pag", {})
        proper = by_method.get("proper_style_pag", {})
        avg_majority = float(majority.get("avg_profile_tokens", 0) or 0)
        avg_proper = float(proper.get("avg_profile_tokens", 0) or 0)
        add(f"{task}: proper_style_profiles_exist", proper.get("num_profiles", 0) > 0, str(proper.get("num_profiles", 0)))
        add(f"{task}: proper_style_profile_longer_than_majority", avg_proper > max(avg_majority * 1.5, avg_majority + 8), f"proper={avg_proper} majority={avg_majority}")
        add(f"{task}: majority_profile_is_weak_baseline", avg_majority <= max(avg_proper, avg_majority) and majority.get("num_profiles", 0) > 0, f"avg={avg_majority}")
        if task == "LaMP-2":
            add("LaMP-2: proper_style_not_majority_only", float(proper.get("majority_label_only_ratio", 1.0)) <= 0.2, str(proper.get("majority_label_only_ratio")))
            add("LaMP-2: proper_style_has_distribution", float(proper.get("has_label_distribution_ratio", 0.0)) >= 0.8, str(proper.get("has_label_distribution_ratio")))
            add("LaMP-2: proper_style_has_topic_tendency", float(proper.get("has_topic_preference_ratio", 0.0)) >= 0.8, str(proper.get("has_topic_preference_ratio")))
        by_task[task] = by_method
    return {
        "status": "PASS" if all(c["status"] == "PASS" for c in checks) else "FAIL",
        "checks": checks,
        "tasks": by_task,
    }


def _debug_flags(row: dict, prompt: str, build: dict, task: str) -> dict:
    low = prompt.lower()
    return {
        "contains_user_profile": "[User Profile]" in prompt or "### User Profile" in prompt,
        "contains_user_history": "[Relevant User History]" in prompt or "### User History" in prompt,
        "contains_soft_context_instruction": "soft personalization context" in low,
        "uses_all_or_truncated_history": str(build.get("history_source", "")).startswith("pag_") and "proper_style" not in str(build.get("history_source", "")),
        "fake_lamp1_citation_decision": task == "LaMP-1" and any(x in low for x in ["user selected citation:", "user cited paper:", "citation decision:", "historical citation label:"]),
        "lamp2_movie_prompt": task == "LaMP-2" and ("which tag does this movie" in low or "movie description" in low),
        "lamp7_next_tweet": task == "LaMP-7" and "next tweet" in low,
    }


def _check_debug_and_metrics(run_root: str, rows: List[dict], profile_quality: dict, manifest: dict) -> dict:
    checks = []

    def add(name: str, ok: bool, note: str = ""):
        checks.append({"name": name, "status": "PASS" if ok else "FAIL", "note": note})

    expected_tasks = [normalize_task(x) for x in (manifest.get("task_list") or REQUIRED_TASKS)]
    expected_methods = list(manifest.get("method_list") or REQUIRED_METHODS)
    add("all_task_method_results_complete", len(rows) == len(expected_tasks) * len(expected_methods), str(len(rows)))
    add("full_kv_only", {r.get("kv_method") for r in rows} == {"full_kv"}, str({r.get("kv_method") for r in rows}))
    add("no_compressed_kv_outputs", not ({"window_kv", "streamingllm_approx", "h2o_shared"} & {r.get("kv_method") for r in rows}))
    add("no_pag_rag", "pag_rag" not in {r.get("prompt_method") for r in rows})
    add("profile_quality_pass", profile_quality.get("status") == "PASS", profile_quality.get("status", ""))

    by_task = {}
    for row in rows:
        by_task.setdefault(row["task"], []).append(row)
    for task in expected_tasks:
        task_rows = by_task.get(task, [])
        methods = {r.get("prompt_method") for r in task_rows}
        add(f"{task}: all_methods_present", set(expected_methods).issubset(methods), str(sorted(methods)))
        no = next((r for r in task_rows if r.get("prompt_method") == "no_profile"), None)
        base_score = float(no["main_score"]) if no and no.get("main_score") not in (None, "") else None
        for row in task_rows:
            score = float(row["main_score"])
            gain = row.get("personalization_gain")
            if gain in (None, ""):
                continue
            gain = float(gain)
            expected = 0.0 if row["prompt_method"] == "no_profile" else (
                base_score - score if row.get("metric_direction") == "lower_is_better" else score - base_score
            )
            if base_score is not None and abs(gain - expected) > 1e-3:
                add(f"{task}: personalization_gain_direction_{row['prompt_method']}", False, f"gain={gain} expected={expected}")
        if task == "LaMP-3":
            add("LaMP-3: mae_lower_is_better", all(r.get("main_metric") == "mae" and r.get("metric_direction") == "lower_is_better" for r in task_rows))

    debug_files = []
    debug_root = os.path.join(run_root, "debug_prompts")
    if os.path.isdir(debug_root):
        for dirpath, _, filenames in os.walk(debug_root):
            for name in filenames:
                if name.endswith(".jsonl"):
                    debug_files.append(os.path.join(dirpath, name))
    add("debug_prompts_exist", len(debug_files) >= len(expected_tasks) * len(expected_methods), str(len(debug_files)))

    debug_rows = []
    for path in debug_files:
        debug_rows.extend(read_jsonl(path))
    add("no_gold_leakage", all(not r.get("gold_label_in_current_instruction") for r in debug_rows))
    add("no_profile_no_history_or_profile", all(not r.get("contains_user_profile") and not r.get("contains_user_history") for r in debug_rows if r.get("prompt_method") == "no_profile"))
    add("rag_no_generated_profile", all(not r.get("contains_user_profile") and not clean_text(r.get("profile", "")) for r in debug_rows if r.get("prompt_method") == "rag"))
    add("proper_style_top1_retrieval", all((r.get("actual_selected_k") or 0) <= 1 and r.get("history_source") == "proper_style_pag_top1_bm25" for r in debug_rows if r.get("prompt_method") == "proper_style_pag"))
    add("proper_style_not_all_history", all(not r.get("uses_all_or_truncated_history") for r in debug_rows if r.get("prompt_method") == "proper_style_pag"))
    add("proper_style_soft_context_instruction", all(r.get("contains_soft_context_instruction") for r in debug_rows if r.get("prompt_method") == "proper_style_pag"))
    add("majority_profile_is_old_weak_baseline", all(r.get("uses_all_or_truncated_history") for r in debug_rows if r.get("prompt_method") == "majority_profile_pag"))
    add("LaMP-1: no_fake_citation_decision", all(not r.get("fake_lamp1_citation_decision") for r in debug_rows if r.get("task") == "LaMP-1"))
    add("LaMP-2: local_article_news_prompt", all(not r.get("lamp2_movie_prompt") for r in debug_rows if r.get("task") == "LaMP-2"))
    add("LaMP-7: paraphrasing_not_next_tweet", all(not r.get("lamp7_next_tweet") for r in debug_rows if r.get("task") == "LaMP-7"))

    required_manifest = ["timestamp", "config_path", "output_dir", "task_list", "method_list", "model_path", "kv_mode", "sample_limit", "slurm_job_ids", "metric_files", "prediction_files", "debug_prompt_files"]
    add("run_manifest_required_keys", all(k in manifest for k in required_manifest), str([k for k in required_manifest if k not in manifest]))
    missing_artifacts = []
    for group in ("metric_files", "prediction_files", "debug_prompt_files"):
        for _, path in (manifest.get(group) or {}).items():
            if path and not os.path.exists(path):
                missing_artifacts.append(path)
    add("run_manifest_artifact_paths_exist", not missing_artifacts, str(missing_artifacts[:5]))

    return {
        "status": "PASS" if all(c["status"] == "PASS" for c in checks) else "FAIL",
        "checks": checks,
        "failed_items": [c for c in checks if c["status"] == "FAIL"],
        "suggested_fix": [] if all(c["status"] == "PASS" for c in checks) else [
            "Inspect debug_prompts for the failed task/method.",
            "Regenerate profile caches for failed profile-quality checks.",
            "Rerun only affected task/method with the v2 Slurm script and RESUME=1.",
        ],
    }


def _write_repro_report(run_root: str, report: dict) -> None:
    write_json(os.path.join(run_root, "reproducibility_check.json"), report)
    lines = ["# Full-KV Main v2 Reproducibility Check", "", f"status: {report['status']}", ""]
    if report.get("failed_items"):
        lines.extend(["## Failed Items", ""])
        lines.extend(f"- {x['name']}: {x.get('note', '')}" for x in report["failed_items"])
        lines.append("")
    if report.get("suggested_fix"):
        lines.extend(["## Suggested Fix", ""])
        lines.extend(f"- {x}" for x in report["suggested_fix"])
        lines.append("")
    lines.extend(["## Checks", ""])
    lines.extend(f"- [{x['status']}] {x['name']} {x.get('note', '')}" for x in report["checks"])
    with open(os.path.join(run_root, "reproducibility_check.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _write_alignment_report(run_root: str, rows: List[dict], profile_quality: dict) -> dict:
    report = {
        "status": "PASS" if profile_quality.get("status") == "PASS" else "FAIL",
        "paper_alignment": "approximation",
        "v1_pag_renamed_to": "majority_profile_pag",
        "new_method": "proper_style_pag",
        "proper_style_pag_profile_generator": "Qwen2.5-7B-Instruct",
        "proper_style_pag_retrieval_k": 1,
        "full_kv_only": True,
        "notes": [
            "majority_profile_pag is a lightweight profile-prior ablation, not faithful prior-work PAG.",
            "proper_style_pag uses rich LLM-generated profiles plus top-1 BM25 history retrieval.",
            "Qwen2.5-7B-Instruct substitutes for Vicuna-7B in the local environment.",
        ],
    }
    write_json(os.path.join(run_root, "pag_v2_alignment_check.json"), report)
    lines = [
        "# PAG v2 Alignment Check",
        "",
        f"status: {report['status']}",
        "",
        "The v1 `pag` implementation is retained as `majority_profile_pag`, a weak majority-prior profile baseline.",
        "The v2 `proper_style_pag` approximates PROPER Appendix A.2 with an LLM-generated profile and top-1 retrieval augmentation.",
        "Profile generator: Qwen2.5-7B-Instruct, used as the local substitute for Vicuna-7B.",
        "KV mode: full_kv only.",
    ]
    with open(os.path.join(run_root, "pag_v2_alignment_check.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return report


def _write_summary_notes(path: str, cfg: dict, preflight: dict, profile_quality: dict, repro: dict, manifest_path: str) -> None:
    lines = [
        "# PROPER-style Prompt Baseline Full-KV Main v2 Summary",
        "",
        f"tasks: {', '.join(cfg.get('tasks', []))}",
        f"prompt_methods: {', '.join(cfg.get('prompt_methods', []))}",
        f"kv_methods: {', '.join(cfg.get('kv_methods', []))}",
        f"max_samples: {cfg.get('max_samples', 0)} (0 means full split)",
        "This stage is full_kv-only prompt baseline reproduction v2, not KV compression.",
        "The v1 pag behavior is reported as majority_profile_pag, a weak profile-prior ablation.",
        "proper_style_pag is rich LLM-generated profile + top-1 BM25 retrieved history + current task.",
        "This v2 full_kv table is the reference condition for later KV robustness analysis.",
        f"manifest: {manifest_path}",
        "",
        "## Preflight",
    ]
    lines.extend(f"- {c['status']}: {c['name']} {c.get('note', '')}" for c in preflight.get("checks", []))
    lines.extend(["", "## Checks", f"- profile_quality: {profile_quality.get('status')}", f"- reproducibility: {repro.get('status')}"])
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _initial_manifest(cfg: dict, args, run_id: str, run_root: str) -> dict:
    job_id = os.environ.get("SLURM_JOB_ID", "")
    log_prefix = f"logs/prompt_baselines/proper_prompt_fullkv_main_v2_{job_id}" if job_id else ""
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_id": run_id,
        "git_commit": _git_commit(),
        "config_path": args.config,
        "output_dir": run_root,
        "task_list": cfg.get("tasks", []),
        "method_list": cfg.get("prompt_methods", []),
        "model_path": cfg.get("model"),
        "kv_mode": ["full_kv"],
        "split": cfg.get("split"),
        "split_type": cfg.get("split_type"),
        "sample_limit": cfg.get("max_samples", 0),
        "resume": bool(args.resume),
        "slurm_job_ids": [job_id] if job_id else [],
        "slurm_logs": {"stdout": f"{log_prefix}.out" if log_prefix else "", "stderr": f"{log_prefix}.err" if log_prefix else ""},
        "profile_cache_paths": {},
        "status_per_task_method": {},
        "metric_files": {},
        "prediction_files": {},
        "debug_prompt_files": {},
    }


def _update_manifest(manifest: dict, task: str, method: str, out_dir: str, pred_path: str, debug_path: str) -> None:
    key = f"{task}__{method}__full_kv"
    manifest["status_per_task_method"][key] = "COMPLETED"
    manifest["metric_files"][key] = os.path.join(out_dir, "metrics.json")
    manifest["prediction_files"][key] = pred_path
    manifest["debug_prompt_files"][key] = debug_path


def main(argv=None):
    args = parse_args(argv)
    cfg = read_yaml(args.config)
    if args.tasks:
        cfg["tasks"] = [normalize_task(x) for x in args.tasks.split(",") if x.strip()]
    if args.max_samples is not None:
        cfg["max_samples"] = int(args.max_samples)
    run_id = args.run_id or os.environ.get("RUN_ID") or timestamp_id()
    run_root = ensure_dir(f"{cfg.get('output_root', 'outputs/proper_prompt_baselines_fullkv_main_v2')}_{run_id}")

    print(f"project_root={os.getcwd()}")
    print(f"config={args.config}")
    print(f"run_id={run_id}")
    print(f"output_dir={run_root}")
    print(f"tasks={cfg.get('tasks')}")
    print(f"prompt_methods={cfg.get('prompt_methods')}")
    print(f"kv_methods={cfg.get('kv_methods')}")
    print(f"model={cfg.get('model')}")
    print(f"max_samples={cfg.get('max_samples')}")
    print(f"seed={cfg.get('seed', 42)}")

    preflight = _preflight(cfg)
    write_json(os.path.join(run_root, "preflight_check.json"), preflight)
    if preflight["status"] != "PASS":
        for check in preflight["checks"]:
            print(f"preflight {check['status']}: {check['name']} {check.get('note', '')}")
        raise SystemExit("Preflight failed; not running full_kv main v2.")

    set_seed(int(cfg.get("seed", 42) or 42))
    shutil.copyfile(args.config, os.path.join(run_root, "config.yaml"))
    logger = Logger(os.path.join(run_root, "logs.txt"))
    model = HFLMWrapper(base._as_model_cfg(cfg))
    prompt_methods = list(cfg.get("prompt_methods") or REQUIRED_METHODS)
    specs = [resolve_prompt_method(x, cfg) for x in prompt_methods]
    manifest = _initial_manifest(cfg, args, run_id, run_root)
    write_json(os.path.join(run_root, "run_manifest.json"), manifest)

    all_rows: List[dict] = []
    all_debug_rows: List[dict] = []
    profile_checks: Dict[str, dict] = {}
    profile_paths: Dict[str, Dict[str, str]] = {}
    debug_samples = int(cfg.get("debug_samples_per_method", 10) or 10)

    for task_raw in cfg.get("tasks", []):
        task = normalize_task(task_raw)
        task_dir = ensure_dir(os.path.join(run_root, task))
        samples = load_lamp_samples({
            "task": task,
            "split": cfg.get("split", "dev"),
            "split_type": cfg.get("split_type", "user"),
            "data_root": cfg.get("data_root", os.environ.get("DATA_ROOT", "data")),
            "max_samples": _sample_limit(cfg),
        })
        logger.log(f"task={task} loaded samples={len(samples)}")
        task_kind = task_type(task)
        metric_name = main_metric(task_kind)
        metric_dir = metric_direction(metric_name)
        profiles_by_method: Dict[str, dict] = {"no_profile": {}, "icl_recent": {}, "rag": {}}
        profile_paths[task] = {}
        profile_checks[task] = {}
        for method in ("majority_profile_pag", "proper_style_pag"):
            pcfg = _method_cfg(cfg, task, method)
            profile_model = model if method == "proper_style_pag" else None
            profiles, path = generate_profiles(samples, task, pcfg, run_root, model=profile_model)
            profiles_by_method[method] = profiles
            profile_paths[task][method] = path
            manifest["profile_cache_paths"][f"{task}__{method}"] = path
            check_path = os.path.join(task_dir, f"{method}_profile_cache_check.json")
            check = write_profile_cache_summary(path, task, check_path, tokenizer=model.tokenizer)
            check["profile_cache_path"] = path
            profile_checks[task][method] = check

        for spec in specs:
            method = spec.display_name
            method_cfg = _method_cfg(cfg, task, method)
            out_dir = ensure_dir(os.path.join(task_dir, f"{method}__full_kv"))
            pred_dir = ensure_dir(os.path.join(run_root, "predictions", task))
            debug_dir = ensure_dir(os.path.join(run_root, "debug_prompts", task))
            pred_path = os.path.join(pred_dir, f"{method}__full_kv.jsonl")
            debug_path = os.path.join(debug_dir, f"{method}__full_kv_examples.jsonl")
            flat_debug_path = os.path.join(run_root, "debug_prompts", f"{task}_{method}.jsonl")
            metrics_json = os.path.join(out_dir, "metrics.json")
            if args.resume and os.path.exists(pred_path) and os.path.exists(debug_path) and os.path.exists(metrics_json):
                row = read_json(metrics_json)
                all_rows.append(row)
                _update_manifest(manifest, task, method, out_dir, pred_path, debug_path)
                continue

            predictions = []
            per_sample = []
            debug_rows = []
            profiles = profiles_by_method.get(method, {})
            for i, sample in enumerate(samples, start=1):
                build = build_prompt(spec, sample, task, method_cfg, profiles)
                prompt = build["prompt"]
                pred, stats = model.generate_with_policy(prompt, FullKVPolicy())
                parsed = parse_prediction(pred, task) if task_kind in {"classification", "rating_regression"} else pred
                prompt_tokens = model.count_prompt_tokens(prompt)
                profile_tokens = _plain_token_count(model, build.get("profile", ""))
                history_tokens = _plain_token_count(model, build.get("history_text", ""))
                retrieved_items = len(build.get("retrieved_history_ids", []) or [])
                predictions.append({
                    "id": sample.get("id"),
                    "sample_id": sample.get("id"),
                    "user_id": sample.get("user_id"),
                    "task": task,
                    "prompt_method": method,
                    "kv_method": "full_kv",
                    "input": sample.get("query", ""),
                    "prediction": pred,
                    "parsed_prediction": parsed,
                    "gold": sample.get("target", ""),
                    "target": sample.get("target", ""),
                    "main_metric": metric_name,
                    "metric_direction": metric_dir,
                    "selected_history_ids": build.get("selected_history_ids", []),
                    "retrieved_history_ids": build.get("retrieved_history_ids", []),
                    "actual_selected_k": build.get("actual_selected_k"),
                    "history_source": build.get("history_source", ""),
                })
                per_sample.append({
                    "id": sample.get("id"),
                    "user_id": sample.get("user_id"),
                    "prompt_tokens": prompt_tokens,
                    "profile_tokens": profile_tokens,
                    "history_tokens": history_tokens,
                    "retrieved_items": retrieved_items,
                    "latency": stats.get("latency"),
                    "tokens_per_second": stats.get("tokens_per_second"),
                    "peak_memory": stats.get("peak_memory"),
                })
                if i <= debug_samples:
                    instruction = task_instruction(task, sample, method_cfg)
                    leak, gold_candidate = base._gold_leak(task, instruction, sample.get("target", ""))
                    debug = {
                        "sample_id": sample.get("id"),
                        "user_id": sample.get("user_id"),
                        "task": task,
                        "prompt_method": method,
                        "kv_method": "full_kv",
                        "prompt": prompt,
                        "gold": sample.get("target", ""),
                        "gold_label_in_current_instruction": leak,
                        "gold_appears_only_as_candidate": gold_candidate,
                        "selected_history_ids": build.get("selected_history_ids", []),
                        "retrieved_history_ids": build.get("retrieved_history_ids", []),
                        "retrieval_scores": build.get("retrieval_scores", []),
                        "requested_k": build.get("requested_k"),
                        "actual_selected_k": build.get("actual_selected_k"),
                        "history_source": build.get("history_source", ""),
                        "profile": build.get("profile", ""),
                        "profile_prompt": build.get("profile_prompt", ""),
                    }
                    debug.update(_debug_flags(debug, prompt, build, task))
                    debug_rows.append(debug)
                    all_debug_rows.append(debug)
                if i % 25 == 0 or i == len(samples):
                    logger.log(f"{task} {method}__full_kv progress {i}/{len(samples)}")

            metric_vals = base._score(task, task_kind, [r["prediction"] for r in predictions], [r["target"] for r in predictions])
            main_score = metric_vals.get(metric_name, 0.0)
            peak_vals = [x.get("peak_memory") for x in per_sample if x.get("peak_memory") is not None]
            tps_vals = [x.get("tokens_per_second") for x in per_sample if x.get("tokens_per_second") is not None]
            row = {
                "task": task,
                "prompt_method": method,
                "kv_method": "full_kv",
                "main_metric": metric_name,
                "metric_direction": metric_dir,
                "main_score": round(float(main_score), 4),
                "accuracy": metric_vals.get("accuracy"),
                "macro_f1": metric_vals.get("macro_f1"),
                "rouge_1": metric_vals.get("rouge_1"),
                "rouge_l": metric_vals.get("rouge_l"),
                "mae": metric_vals.get("mae"),
                "rmse": metric_vals.get("rmse"),
                "personalization_gain": "",
                "compression_drop": 0.0,
                "avg_prompt_tokens": _avg(per_sample, "prompt_tokens"),
                "avg_profile_tokens": _avg(per_sample, "profile_tokens"),
                "avg_history_tokens": _avg(per_sample, "history_tokens"),
                "avg_retrieved_items": _avg(per_sample, "retrieved_items"),
                "latency": _avg(per_sample, "latency"),
                "tokens_per_second": round(mean(tps_vals), 4) if tps_vals else None,
                "peak_memory": max(peak_vals) if peak_vals else None,
                "run_id": run_id,
                "output_dir": out_dir,
            }
            write_jsonl(os.path.join(out_dir, "predictions.jsonl"), predictions)
            write_jsonl(os.path.join(out_dir, "per_sample_stats.jsonl"), per_sample)
            write_json(os.path.join(out_dir, "metrics.json"), row)
            write_jsonl(pred_path, predictions)
            write_jsonl(debug_path, debug_rows)
            write_jsonl(flat_debug_path, debug_rows)
            _update_manifest(manifest, task, method, out_dir, pred_path, debug_path)
            all_rows.append(row)
            write_json(os.path.join(run_root, "run_manifest.json"), manifest)

        task_rows = [r for r in all_rows if r["task"] == task]
        base._apply_personalization_gain(task_rows)
        write_csv(os.path.join(task_dir, "metrics.csv"), task_rows, METRIC_FIELDS)
        write_csv(os.path.join(task_dir, "summary.csv"), task_rows, METRIC_FIELDS)

    base._apply_personalization_gain(all_rows)
    for row in all_rows:
        write_json(os.path.join(row["output_dir"], "metrics.json"), row)
    write_csv(os.path.join(run_root, "metrics.csv"), all_rows, METRIC_FIELDS)
    write_csv(os.path.join(run_root, "summary.csv"), all_rows, METRIC_FIELDS)
    write_json(os.path.join(run_root, "profile_cache_check.json"), profile_checks)
    table_rows, table_md = _render_main_table(all_rows)
    write_csv(os.path.join(run_root, "proper_style_prompt_baseline_table_v2.csv"), table_rows, MAIN_TABLE_FIELDS)
    write_csv(os.path.join(run_root, "proper_style_prompt_baseline_table.csv"), table_rows, MAIN_TABLE_FIELDS)
    with open(os.path.join(run_root, "proper_style_prompt_baseline_table_v2.md"), "w", encoding="utf-8") as f:
        f.write(table_md)
    with open(os.path.join(run_root, "proper_style_prompt_baseline_table.md"), "w", encoding="utf-8") as f:
        f.write(table_md)

    profile_quality = _profile_quality(profile_paths)
    write_json(os.path.join(run_root, "profile_quality_check.json"), profile_quality)
    manifest["status"] = "COMPLETED"
    manifest["num_metric_rows"] = len(all_rows)
    manifest["main_table_csv"] = os.path.join(run_root, "proper_style_prompt_baseline_table_v2.csv")
    manifest["main_table_md"] = os.path.join(run_root, "proper_style_prompt_baseline_table_v2.md")
    write_json(os.path.join(run_root, "run_manifest.json"), manifest)
    repro = _check_debug_and_metrics(run_root, all_rows, profile_quality, manifest)
    _write_repro_report(run_root, repro)
    _write_alignment_report(run_root, all_rows, profile_quality)
    _write_summary_notes(os.path.join(run_root, "summary_notes.md"), cfg, preflight, profile_quality, repro, os.path.join(run_root, "run_manifest.json"))
    manifest["reproducibility_check_status"] = repro.get("status")
    manifest["check_report_path"] = os.path.join(run_root, "reproducibility_check.json")
    manifest["check_report_md_path"] = os.path.join(run_root, "reproducibility_check.md")
    manifest["profile_quality_check"] = os.path.join(run_root, "profile_quality_check.json")
    manifest["pag_v2_alignment_check"] = os.path.join(run_root, "pag_v2_alignment_check.json")
    write_json(os.path.join(run_root, "run_manifest.json"), manifest)
    write_json(os.path.join(run_root, "run_status.json"), {
        "run_id": run_id,
        "status": "COMPLETED" if repro.get("status") == "PASS" else "COMPLETED_WITH_CHECK_FAILURES",
        "output_dir": run_root,
        "tasks": cfg.get("tasks"),
        "prompt_methods": prompt_methods,
        "kv_methods": ["full_kv"],
        "num_rows": len(all_rows),
        "preflight_status": preflight.get("status"),
        "profile_quality_status": profile_quality.get("status"),
        "reproducibility_status": repro.get("status"),
        "manifest": os.path.join(run_root, "run_manifest.json"),
    })
    print(f"proper_prompt_baselines_fullkv_main_v2_output={run_root}")
    if repro.get("status") != "PASS":
        raise SystemExit("v2 reproducibility check failed; see reproducibility_check.md")


if __name__ == "__main__":
    main()

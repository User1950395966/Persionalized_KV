"""Run LaMP-2 PAG v2 sanity under full_kv only.

This runner compares the retained weak majority profile baseline against the
new PROPER/Tan-style PAG approximation. It intentionally uses only FullKVPolicy
and does not call KV compression policy builders.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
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
from src.prompt_baselines.prompt_templates import clean_text, task_instruction
from src.utils.io import ensure_dir, read_jsonl, read_yaml, timestamp_id, write_csv, write_json, write_jsonl
from src.utils.logging import Logger
from src.utils.seed import set_seed


TASK = "LaMP-2"
METHODS = ["no_profile", "rag", "majority_profile_pag", "proper_style_pag"]
METRIC_FIELDS = [
    "task", "prompt_method", "kv_method", "main_metric", "metric_direction", "main_score",
    "accuracy", "macro_f1", "rouge_1", "rouge_l", "mae", "rmse", "personalization_gain",
    "compression_drop", "avg_prompt_tokens", "avg_profile_tokens", "avg_history_tokens",
    "avg_retrieved_items", "latency", "tokens_per_second", "peak_memory", "run_id", "output_dir",
]
COMPARISON_FIELDS = ["task", "method", "main_metric", "accuracy", "avg_profile_tokens", "avg_retrieved_items", "notes"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Run LaMP-2 proper_style_pag full_kv sanity.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--run_id", default=None)
    return ap.parse_args(argv)


def _as_model_cfg(cfg: dict) -> dict:
    return base._as_model_cfg(cfg)


def _avg(rows: List[dict], key: str):
    vals = [r.get(key) for r in rows if r.get(key) not in (None, "")]
    return round(mean(vals), 4) if vals else None


def _plain_token_count(model: HFLMWrapper, text: str) -> int:
    if not text:
        return 0
    return int(len(model.tokenizer(text, add_special_tokens=False).get("input_ids", [])))


def _profile_cache_path(root: str, task: str) -> str:
    return os.path.abspath(os.path.join(root, normalize_task(task), "user_profiles.jsonl"))


def _base_prompt_cfg(cfg: dict) -> dict:
    keys = [
        "rag_k", "retriever", "use_profile_cache", "profile_model", "profile_max_new_tokens",
        "profile_history_tokens", "pag_history_mode", "max_profile_tokens", "max_history_tokens",
        "lamp2_label_space", "proper_style_pag_k", "proper_style_pag_retrieval_k",
        "proper_style_pag_history_tokens", "max_retrieved_history_tokens",
    ]
    out = {k: cfg[k] for k in keys if k in cfg}
    out["seed"] = int(cfg.get("seed", 42) or 42)
    out.setdefault("retriever", "bm25")
    out.setdefault("rag_k", 5)
    out.setdefault("proper_style_pag_k", 1)
    out.setdefault("proper_style_pag_retrieval_k", 1)
    out.setdefault("proper_style_pag_history_tokens", 512)
    out.setdefault("lamp2_label_space", "auto")
    out.setdefault("model_path", cfg.get("model") if isinstance(cfg.get("model"), str) else cfg.get("model", {}).get("path"))
    out.setdefault("dtype", cfg.get("dtype", "bfloat16"))
    out.setdefault("device", cfg.get("device", "cuda"))
    out.setdefault("attn_implementation", cfg.get("attn_implementation", "eager"))
    return out


def _method_cfg(cfg: dict, method: str) -> dict:
    out = _base_prompt_cfg(cfg)
    if method == "majority_profile_pag":
        root = cfg.get("majority_profile_cache_root") or cfg.get("profile_cache_root") or "outputs/profile_cache_majority_profile_pag"
        out.update({
            "profile_style": "majority",
            "profile_method": "majority_profile_pag",
            "profile_model": "heuristic",
            "profile_cache_path": _profile_cache_path(str(root), TASK),
            "pag_history_mode": "truncated",
        })
    elif method == "proper_style_pag":
        root = cfg.get("proper_style_profile_cache_root") or "outputs/profile_cache_proper_style_pag"
        out.update({
            "profile_style": "rich",
            "profile_method": "proper_style_pag",
            "profile_cache_path": _profile_cache_path(str(root), TASK),
            "pag_history_mode": "empty",
            "proper_style_pag_k": 1,
            "proper_style_pag_retrieval_k": 1,
        })
    return out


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
    return bool(re.fullmatch(r"most popular (category|tag):\s*[^.:\n]+", text)) or (
        text.startswith("most popular category:") and len(text.split()) <= 8
    )


def _has_distribution(profile: str) -> bool:
    text = clean_text(profile).lower()
    return bool(re.search(r"\b\d+\s*/\s*\d+\b|\b\d+%", text)) or "frequent categories:" in text


def _has_topic_tendency(profile: str) -> bool:
    text = clean_text(profile).lower()
    return any(k in text for k in ["topic", "content", "historical articles", "tendenc", "snippet", "title"])


def _duplicate_ratio(profiles: List[str]) -> float:
    if not profiles:
        return 0.0
    counts = Counter(profiles)
    return max(counts.values()) / max(1, len(profiles))


def _profile_quality(method_to_path: Dict[str, str]) -> dict:
    by_method = {}
    for method, path in method_to_path.items():
        rows = read_jsonl(path) if path and os.path.exists(path) else []
        profiles = [clean_text(r.get("profile", r.get("profile_text", ""))) for r in rows]
        token_counts = _token_count_from_rows(rows)
        by_method[method] = {
            "path": path,
            "num_profiles": len(rows),
            "avg_profile_tokens": round(mean(token_counts), 4) if token_counts else 0,
            "duplicate_ratio": round(_duplicate_ratio(profiles), 4),
            "majority_label_only_ratio": round(sum(_is_majority_only(p) for p in profiles) / max(1, len(profiles)), 4),
            "has_label_distribution_ratio": round(sum(_has_distribution(p) for p in profiles) / max(1, len(profiles)), 4),
            "has_topic_preference_ratio": round(sum(_has_topic_tendency(p) for p in profiles) / max(1, len(profiles)), 4),
            "examples": profiles[:5],
        }
    majority = by_method.get("majority_profile_pag", {})
    proper = by_method.get("proper_style_pag", {})
    avg_majority = float(majority.get("avg_profile_tokens", 0) or 0)
    avg_proper = float(proper.get("avg_profile_tokens", 0) or 0)
    checks = []
    def add(name: str, ok: bool, note: str = ""):
        checks.append({"name": name, "status": "PASS" if ok else "FAIL", "note": note})

    add("proper_style_profiles_exist", proper.get("num_profiles", 0) > 0, str(proper.get("num_profiles", 0)))
    add("proper_style_profile_longer_than_majority", avg_proper > max(avg_majority * 2.0, avg_majority + 10), f"proper={avg_proper} majority={avg_majority}")
    add("proper_style_not_majority_only", float(proper.get("majority_label_only_ratio", 1.0)) <= 0.2, str(proper.get("majority_label_only_ratio")))
    add("proper_style_has_distribution", float(proper.get("has_label_distribution_ratio", 0.0)) >= 0.8, str(proper.get("has_label_distribution_ratio")))
    add("proper_style_has_topic_tendency", float(proper.get("has_topic_preference_ratio", 0.0)) >= 0.8, str(proper.get("has_topic_preference_ratio")))
    return {
        "task": TASK,
        "status": "PASS" if all(c["status"] == "PASS" for c in checks) else "FAIL",
        "checks": checks,
        "methods": by_method,
    }


def _gold_leak(instruction: str, target: str) -> tuple[bool, bool]:
    return base._gold_leak(TASK, instruction, target)


def _preflight(cfg: dict) -> dict:
    checks = []
    def add(name: str, ok: bool, note: str = ""):
        checks.append({"name": name, "status": "PASS" if ok else "FAIL", "note": note})

    tasks = [normalize_task(x) for x in cfg.get("tasks", [])]
    methods = list(cfg.get("prompt_methods", []))
    kv_methods = [str(x).lower() for x in cfg.get("kv_methods", [])]
    add("task_is_lamp2_only", tasks == [TASK], str(tasks))
    add("methods_are_pag_v2_matrix", methods == METHODS, str(methods))
    add("kv_methods_full_kv_only", kv_methods == ["full_kv"], str(kv_methods))
    add("no_pag_rag", "pag_rag" not in methods, str(methods))
    add("no_compressed_kv_methods", not ({"window_kv", "streamingllm_approx", "h2o_shared"} & set(kv_methods)), str(kv_methods))
    add("proper_style_pag_top1", int(cfg.get("proper_style_pag_k", 1) or 1) == 1, str(cfg.get("proper_style_pag_k", 1)))
    return {"status": "PASS" if all(c["status"] == "PASS" for c in checks) else "FAIL", "checks": checks}


def _write_check_reports(run_root: str, checks: List[dict], failed_suggestions: List[str]) -> dict:
    status = "PASS" if all(c["status"] == "PASS" for c in checks) else "FAIL"
    report = {
        "status": status,
        "checks": checks,
        "failed_items": [c for c in checks if c["status"] == "FAIL"],
        "suggested_fix": failed_suggestions if status == "FAIL" else [],
    }
    write_json(os.path.join(run_root, "reproducibility_check.json"), report)
    lines = ["# PAG v2 Reproducibility Check", "", f"status: {status}", ""]
    for check in checks:
        note = f" - {check.get('note')}" if check.get("note") else ""
        lines.append(f"[{check['status']}] {check['name']}{note}")
    if report["failed_items"]:
        lines.extend(["", "## Suggested Fix"])
        lines.extend(f"- {x}" for x in failed_suggestions)
    with open(os.path.join(run_root, "reproducibility_check.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return report


def _write_alignment_report(run_root: str, rows: List[dict], profile_quality: dict) -> dict:
    by_method = {r["prompt_method"]: r for r in rows}
    status = "PASS" if profile_quality.get("status") == "PASS" else "FAIL"
    report = {
        "status": status,
        "paper_alignment": "approximation",
        "current_pag_renamed_to": "majority_profile_pag",
        "new_method": "proper_style_pag",
        "proper_style_pag_profile_generator": "Qwen2.5-7B-Instruct",
        "proper_style_pag_retrieval_k": 1,
        "full_kv_only": True,
        "notes": [
            "majority_profile_pag is a lightweight majority-label prior baseline.",
            "proper_style_pag uses an LLM-generated rich profile plus top-1 BM25 history retrieval.",
            "This approximates PROPER/Tan-style PAG but uses Qwen2.5-7B-Instruct instead of Vicuna-7B.",
        ],
        "metric_rows": by_method,
    }
    write_json(os.path.join(run_root, "pag_v2_alignment_check.json"), report)
    lines = [
        "# PAG v2 Alignment Check",
        "",
        f"status: {status}",
        "",
        "The previous `pag` implementation is retained as `majority_profile_pag`, a lightweight label-prior profile baseline.",
        "The new `proper_style_pag` approximates PROPER Appendix A.2 with an LLM-generated profile and top-1 retrieval.",
        "Profile generator: Qwen2.5-7B-Instruct, used as the local substitute for Vicuna-7B.",
        "KV mode: full_kv only.",
        "",
        "## Method Summary",
        "",
        "| Method | Definition | Avg Profile Tokens | Avg Retrieved Items |",
        "|---|---|---:|---:|",
    ]
    for method in METHODS:
        row = by_method.get(method, {})
        definition = {
            "no_profile": "current task only; no user profile/history",
            "rag": "top-k retrieved user history; no generated profile",
            "majority_profile_pag": "legacy weak majority-label profile prior plus truncated history",
            "proper_style_pag": "rich LLM profile plus top-1 retrieved history",
        }[method]
        lines.append(f"| {method} | {definition} | {row.get('avg_profile_tokens', '')} | {row.get('avg_retrieved_items', '')} |")
    with open(os.path.join(run_root, "pag_v2_alignment_check.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return report


def _method_note(method: str) -> str:
    if method == "majority_profile_pag":
        return "weak majority-label prior baseline retained from old pag"
    if method == "proper_style_pag":
        return "rich LLM-generated profile + top-1 retrieved history"
    if method == "rag":
        return "retrieval-only history baseline; no generated profile"
    return "current article only; no user history/profile"


def _render_comparison(rows: List[dict]) -> tuple[List[dict], str]:
    out_rows = []
    lines = [
        "# LaMP-2 PAG v2 Sanity Comparison",
        "",
        "| Task | Method | Main Metric | Accuracy | Avg Profile Tokens | Avg Retrieved Items | Notes |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for method in METHODS:
        row = next((r for r in rows if r.get("prompt_method") == method), {})
        out = {
            "task": TASK,
            "method": method,
            "main_metric": "Accuracy ↑",
            "accuracy": row.get("accuracy", ""),
            "avg_profile_tokens": row.get("avg_profile_tokens", ""),
            "avg_retrieved_items": row.get("avg_retrieved_items", ""),
            "notes": _method_note(method),
        }
        out_rows.append(out)
        acc = "" if out["accuracy"] in (None, "") else f"{float(out['accuracy']):.4f}"
        prof = "" if out["avg_profile_tokens"] in (None, "") else f"{float(out['avg_profile_tokens']):.2f}"
        ret = "" if out["avg_retrieved_items"] in (None, "") else f"{float(out['avg_retrieved_items']):.2f}"
        lines.append(f"| {TASK} | {method} | Accuracy ↑ | {acc} | {prof} | {ret} | {out['notes']} |")
    return out_rows, "\n".join(lines) + "\n"


def _write_summary(run_root: str, cfg: dict, rows: List[dict], profile_quality: dict, repro: dict) -> None:
    proper = next((r for r in rows if r["prompt_method"] == "proper_style_pag"), {})
    rag = next((r for r in rows if r["prompt_method"] == "rag"), {})
    majority = next((r for r in rows if r["prompt_method"] == "majority_profile_pag"), {})
    recommendation = "include proper_style_pag in a 6-task full_kv main v2 before KV pilot" if repro.get("status") == "PASS" else "fix failed PAG v2 checks before a 6-task v2 run"
    lines = [
        "# LaMP-2 PROPER-style PAG v2 Sanity Summary",
        "",
        f"output_dir: {run_root}",
        f"model: {cfg.get('model')}",
        "kv_methods: full_kv only",
        "compressed KV methods were not used.",
        "",
        "## Main Result",
        "",
        f"- no_profile/rag/majority_profile_pag/proper_style_pag were run on {cfg.get('max_samples')} LaMP-2 dev samples.",
        f"- RAG accuracy: {rag.get('accuracy')}",
        f"- majority_profile_pag accuracy: {majority.get('accuracy')}",
        f"- proper_style_pag accuracy: {proper.get('accuracy')}",
        f"- profile quality status: {profile_quality.get('status')}",
        f"- reproducibility check status: {repro.get('status')}",
        "",
        "## Interpretation",
        "",
        "proper_style_pag is not required to outperform RAG in this sanity. LaMP-2 may benefit strongly from directly retrieved similar historical articles.",
        "The key criterion is that proper_style_pag is a richer profile-based approximation of the prior-work PAG baseline than majority_profile_pag.",
        "",
        "## Recommendation",
        "",
        f"- {recommendation}.",
        "- Do not start KV compression from the weak `majority_profile_pag` if the paper baseline is intended to mean prior-work profile-augmented generation.",
    ]
    with open(os.path.join(run_root, "summary_notes.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main(argv=None):
    args = parse_args(argv)
    cfg = read_yaml(args.config)
    run_id = args.run_id or os.environ.get("RUN_ID") or timestamp_id()
    run_root = ensure_dir(f"{cfg.get('output_root', 'outputs/proper_style_pag_lamp2_sanity')}_{run_id}")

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
        raise SystemExit("Preflight failed; not running PAG v2 sanity.")

    set_seed(int(cfg.get("seed", 42) or 42))
    shutil.copyfile(args.config, os.path.join(run_root, "config.yaml"))
    logger = Logger(os.path.join(run_root, "logs.txt"))
    model = HFLMWrapper(_as_model_cfg(cfg))
    samples = load_lamp_samples({
        "task": TASK,
        "split": cfg.get("split", "dev"),
        "split_type": cfg.get("split_type", "user"),
        "data_root": cfg.get("data_root", os.environ.get("DATA_ROOT", "data")),
        "max_samples": int(cfg.get("max_samples", 100) or 100),
    })
    task_kind = task_type(TASK)
    metric_name = main_metric(task_kind)
    metric_dir = metric_direction(metric_name)
    debug_samples = int(cfg.get("debug_samples_per_method", 20) or 20)

    profiles_by_method: Dict[str, dict] = {"no_profile": {}, "rag": {}}
    profile_paths: Dict[str, str] = {}
    profile_checks = {}
    for method in ("majority_profile_pag", "proper_style_pag"):
        pcfg = _method_cfg(cfg, method)
        profile_model = model if method == "proper_style_pag" else None
        profiles, path = generate_profiles(samples, TASK, pcfg, run_root, model=profile_model)
        profiles_by_method[method] = profiles
        profile_paths[method] = path
        check_path = os.path.join(run_root, f"{method}_profile_cache_check.json")
        check = write_profile_cache_summary(path, TASK, check_path, tokenizer=model.tokenizer)
        check["profile_cache_path"] = path
        profile_checks[method] = check
    write_json(os.path.join(run_root, "profile_cache_check.json"), profile_checks)

    all_rows = []
    all_debug_rows = []
    manifest = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_id": run_id,
        "config_path": args.config,
        "output_dir": run_root,
        "task_list": [TASK],
        "method_list": METHODS,
        "model_path": cfg.get("model"),
        "kv_mode": ["full_kv"],
        "sample_limit": cfg.get("max_samples"),
        "slurm_job_ids": [os.environ.get("SLURM_JOB_ID", "")] if os.environ.get("SLURM_JOB_ID") else [],
        "slurm_logs": {
            "stdout": f"logs/prompt_baselines/proper_style_pag_lamp2_{os.environ.get('SLURM_JOB_ID', '')}.out",
            "stderr": f"logs/prompt_baselines/proper_style_pag_lamp2_{os.environ.get('SLURM_JOB_ID', '')}.err",
        },
        "profile_cache_paths": profile_paths,
        "prediction_files": {},
        "debug_prompt_files": {},
        "metric_files": {},
    }

    for method in METHODS:
        spec = resolve_prompt_method(method, cfg)
        method_cfg = _method_cfg(cfg, method)
        out_dir = ensure_dir(os.path.join(run_root, TASK, f"{spec.display_name}__full_kv"))
        pred_path = os.path.join(ensure_dir(os.path.join(run_root, "predictions")), f"{TASK}_{spec.display_name}.jsonl")
        debug_path = os.path.join(ensure_dir(os.path.join(run_root, "debug_prompts")), f"{TASK}_{spec.display_name}.jsonl")
        predictions = []
        per_sample = []
        debug_rows = []
        profiles = profiles_by_method.get(spec.display_name, {})
        for i, sample in enumerate(samples, start=1):
            build = build_prompt(spec, sample, TASK, method_cfg, profiles)
            prompt = build["prompt"]
            pred, stats = model.generate_with_policy(prompt, FullKVPolicy())
            parsed = parse_prediction(pred, TASK)
            prompt_tokens = model.count_prompt_tokens(prompt)
            profile_tokens = _plain_token_count(model, build.get("profile", ""))
            history_tokens = _plain_token_count(model, build.get("history_text", ""))
            retrieved_items = len(build.get("retrieved_history_ids", []) or [])
            predictions.append({
                "id": sample.get("id"),
                "sample_id": sample.get("id"),
                "user_id": sample.get("user_id"),
                "task": TASK,
                "prompt_method": spec.display_name,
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
                "profile": build.get("profile", ""),
            })
            per_sample.append({
                "id": sample.get("id"),
                "user_id": sample.get("user_id"),
                "prompt_tokens": prompt_tokens,
                "profile_tokens": profile_tokens,
                "history_tokens": history_tokens,
                "retrieved_items": retrieved_items,
                "actual_selected_k": build.get("actual_selected_k"),
                "latency": stats.get("latency"),
                "tokens_per_second": stats.get("tokens_per_second"),
                "peak_memory": stats.get("peak_memory"),
            })
            if i <= debug_samples:
                instruction = task_instruction(TASK, sample, method_cfg)
                leak, gold_candidate = _gold_leak(instruction, sample.get("target", ""))
                debug = {
                    "sample_id": sample.get("id"),
                    "user_id": sample.get("user_id"),
                    "task": TASK,
                    "prompt_method": spec.display_name,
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
                    "contains_user_profile": "[User Profile]" in prompt or "### User Profile" in prompt,
                    "contains_user_history": "[Relevant User History]" in prompt or "### User History" in prompt,
                    "contains_soft_context_instruction": "soft personalization context" in prompt.lower(),
                    "uses_all_or_truncated_history": str(build.get("history_source", "")).startswith("pag_") and "proper_style" not in str(build.get("history_source", "")),
                }
                debug_rows.append(debug)
                all_debug_rows.append(debug)
            if i % 10 == 0 or i == len(samples):
                logger.log(f"{TASK} {spec.display_name}__full_kv progress {i}/{len(samples)}")
        metric_vals = base._score(TASK, task_kind, [r["prediction"] for r in predictions], [r["target"] for r in predictions])
        main_score = metric_vals.get(metric_name, 0.0)
        peak_vals = [x.get("peak_memory") for x in per_sample if x.get("peak_memory") is not None]
        tps_vals = [x.get("tokens_per_second") for x in per_sample if x.get("tokens_per_second") is not None]
        row = {
            "task": TASK,
            "prompt_method": spec.display_name,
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
        manifest["prediction_files"][spec.display_name] = pred_path
        manifest["debug_prompt_files"][spec.display_name] = debug_path
        manifest["metric_files"][spec.display_name] = os.path.join(out_dir, "metrics.json")
        all_rows.append(row)

    base._apply_personalization_gain(all_rows)
    for row in all_rows:
        write_json(os.path.join(row["output_dir"], "metrics.json"), row)
    write_csv(os.path.join(run_root, "metrics.csv"), all_rows, METRIC_FIELDS)
    write_csv(os.path.join(run_root, "summary.csv"), all_rows, METRIC_FIELDS)
    table_rows, table_md = _render_comparison(all_rows)
    write_csv(os.path.join(run_root, "proper_style_pag_lamp2_comparison.csv"), table_rows, COMPARISON_FIELDS)
    with open(os.path.join(run_root, "proper_style_pag_lamp2_comparison.md"), "w", encoding="utf-8") as f:
        f.write(table_md)

    profile_quality = _profile_quality(profile_paths)
    write_json(os.path.join(run_root, "lamp2_profile_quality_check.json"), profile_quality)

    check_items = list(preflight["checks"])
    def add(name: str, ok: bool, note: str = ""):
        check_items.append({"name": name, "status": "PASS" if ok else "FAIL", "note": note})

    add("all_task_method_results_complete", len(all_rows) == len(METHODS), str(len(all_rows)))
    add("all_debug_prompts_exist", all(os.path.exists(p) for p in manifest["debug_prompt_files"].values()), str(manifest["debug_prompt_files"]))
    add("no_profile_has_no_history_or_profile", all(not r["contains_user_profile"] and not r["contains_user_history"] for r in all_debug_rows if r["prompt_method"] == "no_profile"))
    add("rag_has_no_generated_profile", all(not r["contains_user_profile"] and not clean_text(r.get("profile", "")) for r in all_debug_rows if r["prompt_method"] == "rag"))
    add("proper_style_uses_top1_retrieval", all((r.get("actual_selected_k") or 0) <= 1 and r.get("history_source") == "proper_style_pag_top1_bm25" for r in all_debug_rows if r["prompt_method"] == "proper_style_pag"))
    add("proper_style_not_all_history", all(not r.get("uses_all_or_truncated_history") for r in all_debug_rows if r["prompt_method"] == "proper_style_pag"))
    add("proper_style_has_soft_context_instruction", all(r.get("contains_soft_context_instruction") for r in all_debug_rows if r["prompt_method"] == "proper_style_pag"))
    add("gold_label_not_leaked_as_instruction", all(not r.get("gold_label_in_current_instruction") for r in all_debug_rows))
    add("lamp2_article_news_categories", set(LAMP2_CATEGORIES).issuperset({clean_text(s.get("target", "")).lower() for s in samples if s.get("target", "")}), "local LaMP-2 category labels")
    add("profile_quality_pass", profile_quality.get("status") == "PASS", profile_quality.get("status", ""))
    suggestions = [
        "Regenerate proper_style_pag profiles with profile_style=rich and a separate cache root.",
        "Verify proper_style_pag prompt uses top-1 retrieval and does not fall back to truncated all-history PAG.",
        "Inspect debug_prompts for unexpected profile/history injection or label leakage.",
    ]
    repro = _write_check_reports(run_root, check_items, suggestions)
    _write_alignment_report(run_root, all_rows, profile_quality)
    _write_summary(run_root, cfg, all_rows, profile_quality, repro)

    manifest.update({
        "status": "COMPLETED" if repro.get("status") == "PASS" else "COMPLETED_WITH_CHECK_FAILURES",
        "metrics_csv": os.path.join(run_root, "metrics.csv"),
        "summary_csv": os.path.join(run_root, "summary.csv"),
        "comparison_csv": os.path.join(run_root, "proper_style_pag_lamp2_comparison.csv"),
        "comparison_md": os.path.join(run_root, "proper_style_pag_lamp2_comparison.md"),
        "profile_quality_check": os.path.join(run_root, "lamp2_profile_quality_check.json"),
        "reproducibility_check": os.path.join(run_root, "reproducibility_check.json"),
        "pag_v2_alignment_check": os.path.join(run_root, "pag_v2_alignment_check.json"),
    })
    write_json(os.path.join(run_root, "run_manifest.json"), manifest)
    write_json(os.path.join(run_root, "run_status.json"), {
        "run_id": run_id,
        "status": manifest["status"],
        "output_dir": run_root,
        "tasks": [TASK],
        "prompt_methods": METHODS,
        "kv_methods": ["full_kv"],
        "num_rows": len(all_rows),
        "reproducibility_status": repro.get("status"),
        "profile_quality_status": profile_quality.get("status"),
    })
    print(f"proper_style_pag_lamp2_sanity_output={run_root}")


if __name__ == "__main__":
    main()

"""Run PROPER-style prompt baseline full_kv main experiment.

This stage intentionally uses full_kv only. It excludes pag_rag and all KV
compression/eviction policies.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from datetime import datetime
from statistics import mean
from typing import Dict, List, Optional

from scripts import run_proper_prompt_baselines_fullkv_sanity as base
from src.data.lamp_loader import load_lamp_samples, normalize_task, task_type
from src.evaluation.metrics import main_metric, metric_direction, parse_prediction
from src.kv import build_kv_policy, canonical_kv_method
from src.models.hf_lm_wrapper import HFLMWrapper
from src.prompt_baselines.debug_utils import kv_retention_row, write_profile_cache_summary
from src.prompt_baselines.profile_generation import generate_profiles
from src.prompt_baselines.prompt_baseline_registry import build_prompt, resolve_prompt_method
from src.prompt_baselines.prompt_templates import task_instruction
from src.utils.io import ensure_dir, read_yaml, timestamp_id, write_csv, write_json, write_jsonl
from src.utils.logging import Logger
from src.utils.seed import set_seed

METRIC_FIELDS = list(base.METRIC_FIELDS)
MAIN_TABLE_FIELDS = ["task", "main_metric", "no_profile", "ICL", "RAG", "PAG", "best_method", "notes"]
METHOD_TO_COL = {"no_profile": "no_profile", "icl_recent": "ICL", "rag": "RAG", "pag": "PAG"}
REQUIRED_TASKS = ["LaMP-1", "LaMP-2", "LaMP-3", "LaMP-4", "LaMP-5", "LaMP-7"]
REQUIRED_METHODS = ["no_profile", "icl_recent", "rag", "pag"]
TASK_MAIN_LABELS = {
    "LaMP-1": "Acc ↑",
    "LaMP-2": "Acc ↑",
    "LaMP-3": "MAE ↓",
    "LaMP-4": "R-L ↑",
    "LaMP-5": "R-L ↑",
    "LaMP-7": "R-L ↑",
}
TASK_NOTES = {
    "LaMP-1": "Citation identification; history is author historical papers, not citation decisions.",
    "LaMP-2": "Local Article/News Category Classification; not PROPER LaMP-2M movie tagging.",
    "LaMP-3": "MAE is lower-is-better; gain = no_profile_mae - current_mae.",
    "LaMP-4": "News headline generation; main metric ROUGE-L.",
    "LaMP-5": "Scholarly title generation; main metric ROUGE-L.",
    "LaMP-7": "Tweet paraphrasing; not next-tweet generation.",
}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Run PROPER-style full_kv prompt baseline main experiment.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--run_id", default=None)
    ap.add_argument("--tasks", default=None, help="Optional comma-separated task override for by-task Slurm runs.")
    ap.add_argument("--max_samples", type=int, default=None, help="Override config max_samples. 0 means full split.")
    ap.add_argument("--resume", action="store_true", help="Skip task/method outputs that already exist in this run directory.")
    return ap.parse_args(argv)


def _git_commit() -> Optional[str]:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=os.getcwd(), stderr=subprocess.DEVNULL, text=True).strip()
        return out or None
    except Exception:
        return None


def _sample_limit(cfg: dict) -> int:
    value = cfg.get("max_samples", 0)
    return int(value or 0)


def _method_display(method: str) -> str:
    return METHOD_TO_COL.get(method, method)


def _best_method(task: str, row_by_method: Dict[str, dict]) -> str:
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
        "# PROPER-style Prompt Baseline Full-KV Main Table",
        "",
        "| Task | Main Metric | no_profile | ICL | RAG | PAG | Best Method | Notes |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for task in REQUIRED_TASKS:
        row_by_method = by_task.get(task, {})
        out = {
            "task": base.TASK_LABELS[task],
            "main_metric": TASK_MAIN_LABELS[task],
            "best_method": _best_method(task, row_by_method),
            "notes": TASK_NOTES[task],
        }
        vals = []
        for method, col in METHOD_TO_COL.items():
            val = row_by_method.get(method, {}).get("main_score")
            out[col] = val
            vals.append("" if val in (None, "") else f"{float(val):.4f}")
        csv_rows.append(out)
        md.append(
            f"| {out['task']} | {out['main_metric']} | {vals[0]} | {vals[1]} | {vals[2]} | {vals[3]} | {out['best_method']} | {out['notes']} |"
        )
    return csv_rows, "\n".join(md) + "\n"


def _write_summary_notes(path: str, cfg: dict, rows: List[dict], profile_checks: dict, preflight: dict, manifest_path: str) -> None:
    lines = [
        "# PROPER-style Prompt Baseline Full-KV Main Summary",
        "",
        f"tasks: {', '.join(cfg.get('tasks', []))}",
        f"prompt_methods: {', '.join(cfg.get('prompt_methods', []))}",
        f"kv_methods: {', '.join(cfg.get('kv_methods', []))}",
        f"max_samples: {cfg.get('max_samples', 0)} (0 means full split)",
        "This stage freezes the PROPER-style prompt-based personalization baseline under full_kv.",
        "KV compression policies such as window_kv, streamingllm_approx, and h2o_shared are intentionally not used in this stage.",
        "The resulting full_kv table will serve as the reference condition for later compression_drop and robustness analysis.",
        "LaMP-2 naming: LaMP-2: Local Article/News Category Classification; do not compare absolute scores to PROPER LaMP-2M movie-tagging.",
        "LaMP-3 main metric: mae, lower_is_better.",
        "LaMP-1 history: author historical papers, not historical citation decisions.",
        "pag_rag is excluded from this main-table run.",
        f"manifest: {manifest_path}",
        "",
        "## Preflight",
    ]
    for check in preflight.get("checks", []):
        lines.append(f"- {check['status']}: {check['name']} {check.get('note', '')}")
    lines.extend(["", "## Profile Cache Checks"])
    for task, check in profile_checks.items():
        lines.append(f"- {task}: profiles={check.get('num_profiles')} empty={check.get('empty_profile_count')} duplicate_ratio={check.get('duplicate_profile_ratio')} cache_used={check.get('cache_used')} path={check.get('profile_cache_path')}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _initial_manifest(cfg: dict, args, run_id: str, run_root: str, config_path: str) -> dict:
    log_dir = "logs/prompt_baselines"
    slurm_job_id = os.environ.get("SLURM_JOB_ID", "")
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_id": run_id,
        "git_commit": _git_commit(),
        "config_path": config_path,
        "output_dir": run_root,
        "task_list": cfg.get("tasks", []),
        "method_list": cfg.get("prompt_methods", []),
        "model_path": cfg.get("model"),
        "kv_mode": cfg.get("kv_methods", []),
        "split": cfg.get("split"),
        "split_type": cfg.get("split_type"),
        "sample_limit": cfg.get("max_samples", 0),
        "resume": bool(args.resume),
        "slurm_job_ids": [slurm_job_id] if slurm_job_id else [],
        "slurm_logs": {
            "stdout": os.path.join(log_dir, f"proper_prompt_fullkv_main_{slurm_job_id}.out") if slurm_job_id else "",
            "stderr": os.path.join(log_dir, f"proper_prompt_fullkv_main_{slurm_job_id}.err") if slurm_job_id else "",
        },
        "status_per_task_method": {},
        "metric_files": {},
        "prediction_files": {},
        "debug_prompt_files": {},
        "profile_cache_check_path": os.path.join(run_root, "profile_cache_check.json"),
        "check_report_path": os.path.join(run_root, "reproducibility_check.json"),
        "check_report_md_path": os.path.join(run_root, "reproducibility_check.md"),
    }


def _update_manifest_files(manifest: dict, task: str, method: str, kv_method: str, out_dir: str, pred_path: str, debug_path: str) -> None:
    key = f"{task}__{method}__{kv_method}"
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
    run_root = ensure_dir(f"{cfg.get('output_root', 'outputs/proper_prompt_baselines_fullkv_main')}_{run_id}")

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

    preflight = base._preflight(cfg)
    write_json(os.path.join(run_root, "preflight_check.json"), preflight)
    if preflight["status"] != "PASS":
        for check in preflight["checks"]:
            print(f"preflight {check['status']}: {check['name']} {check.get('note', '')}")
        raise SystemExit("Preflight failed; not running full_kv main.")

    set_seed(int(cfg.get("seed", 42) or 42))
    if not os.path.exists(os.path.join(run_root, "config.yaml")):
        shutil.copyfile(args.config, os.path.join(run_root, "config.yaml"))
    manifest = _initial_manifest(cfg, args, run_id, run_root, args.config)
    write_json(os.path.join(run_root, "run_manifest.json"), manifest)

    logger = Logger(os.path.join(run_root, "logs.txt"))
    logger.log(f"run_id={run_id} output_dir={run_root}")
    model = HFLMWrapper(base._as_model_cfg(cfg))
    prompt_methods = list(cfg.get("prompt_methods") or REQUIRED_METHODS)
    specs = [resolve_prompt_method(x, cfg) for x in prompt_methods]
    kv_methods = [canonical_kv_method(x) for x in cfg.get("kv_methods", ["full_kv"])]
    all_rows: List[dict] = []
    profile_checks: Dict[str, dict] = {}
    debug_kv_rows: List[dict] = []
    debug_samples = int(cfg.get("debug_samples_per_method", 10) or 10)

    for task_raw in cfg.get("tasks", []):
        task = normalize_task(task_raw)
        task_dir = ensure_dir(os.path.join(run_root, task))
        logger.log(f"task={task} loading samples")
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
        prompt_cfg = base._prompt_cfg(cfg, task)
        profiles = {}
        if any(spec.method == "pag" for spec in specs):
            profiles, profile_path = generate_profiles(samples, task, prompt_cfg, run_root, model=model)
            out_check = os.path.join(task_dir, "profile_cache_check.json")
            check = write_profile_cache_summary(profile_path, task, out_check, tokenizer=model.tokenizer)
            check["profile_cache_path"] = profile_path
            profile_checks[task] = check
        for spec in specs:
            for kv_method in kv_methods:
                out_dir = ensure_dir(os.path.join(task_dir, f"{spec.display_name}__{kv_method}"))
                pred_dir = ensure_dir(os.path.join(run_root, "predictions", task))
                dbg_nested_dir = ensure_dir(os.path.join(run_root, "debug_prompts", task))
                pred_path = os.path.join(pred_dir, f"{spec.display_name}__{kv_method}.jsonl")
                debug_path = os.path.join(dbg_nested_dir, f"{spec.display_name}__{kv_method}_examples.jsonl")
                flat_debug_path = os.path.join(run_root, "debug_prompts", f"{task}_{spec.display_name}.jsonl")
                metrics_json = os.path.join(out_dir, "metrics.json")
                if args.resume and os.path.exists(pred_path) and os.path.exists(metrics_json) and os.path.exists(debug_path):
                    logger.log(f"{task} {spec.display_name}__{kv_method} skip existing")
                    row = base.read_json(metrics_json) if hasattr(base, "read_json") else None
                    if row:
                        all_rows.append(row)
                    _update_manifest_files(manifest, task, spec.display_name, kv_method, out_dir, pred_path, debug_path)
                    continue
                predictions = []
                per_sample = []
                debug_rows = []
                for i, sample in enumerate(samples, start=1):
                    build = build_prompt(spec, sample, task, prompt_cfg, profiles)
                    prompt = build["prompt"]
                    policy = build_kv_policy(kv_method, {"kv_budget": None})
                    pred, stats = model.generate_with_policy(prompt, policy)
                    parsed = parse_prediction(pred, task) if task_kind in {"classification", "rating_regression"} else pred
                    prompt_tokens = model.count_prompt_tokens(prompt)
                    profile_tokens = base._plain_token_count(model, build.get("profile", ""))
                    history_tokens = base._plain_token_count(model, build.get("history_text", ""))
                    predictions.append({
                        "id": sample.get("id"),
                        "sample_id": sample.get("id"),
                        "user_id": sample.get("user_id"),
                        "task": task,
                        "prompt_method": spec.display_name,
                        "kv_method": kv_method,
                        "input": sample.get("query", ""),
                        "prediction": pred,
                        "parsed_prediction": parsed,
                        "gold": sample.get("target", ""),
                        "target": sample.get("target", ""),
                        "main_metric": metric_name,
                        "metric_direction": metric_dir,
                    })
                    per_sample.append({
                        "id": sample.get("id"), "user_id": sample.get("user_id"), "prompt_tokens": prompt_tokens,
                        "profile_tokens": profile_tokens, "history_tokens": history_tokens,
                        "latency": stats.get("latency"), "tokens_per_second": stats.get("tokens_per_second"),
                        "peak_memory": stats.get("peak_memory"),
                    })
                    debug_kv_rows.append(kv_retention_row(
                        task=task, sample=sample, prompt_method=spec.display_name, kv_method=kv_method,
                        prompt=prompt, prompt_tokens=prompt_tokens, stats=stats, policy=policy, cfg={"kv_budget": None},
                    ))
                    if i <= debug_samples:
                        instruction = task_instruction(task, sample, prompt_cfg)
                        leak, gold_candidate = base._gold_leak(task, instruction, sample.get("target", ""))
                        debug_rows.append({
                            "sample_id": sample.get("id"), "user_id": sample.get("user_id"), "task": task,
                            "prompt_method": spec.display_name, "kv_method": kv_method, "prompt": prompt,
                            "gold": sample.get("target", ""), "gold_label_in_current_instruction": leak,
                            "gold_appears_only_as_candidate": gold_candidate,
                            "selected_history_ids": build.get("selected_history_ids", []),
                            "retrieved_history_ids": build.get("retrieved_history_ids", []),
                            "retrieval_scores": build.get("retrieval_scores", []),
                            "requested_k": build.get("requested_k"), "actual_selected_k": build.get("actual_selected_k"),
                            "prompt_tail_contains_user_instruction": "### User Instruction" in prompt and prompt.rstrip().endswith(instruction),
                            "profile_prompt": build.get("profile_prompt", ""),
                            "history_source": build.get("history_source", ""),
                        })
                    if i % 25 == 0 or i == len(samples):
                        logger.log(f"{task} {spec.display_name}__{kv_method} progress {i}/{len(samples)}")
                preds = [r["prediction"] for r in predictions]
                golds = [r["target"] for r in predictions]
                metric_vals = base._score(task, task_kind, preds, golds)
                main_score = metric_vals.get(metric_name, 0.0)
                peak_vals = [x.get("peak_memory") for x in per_sample if x.get("peak_memory") is not None]
                tps_vals = [x.get("tokens_per_second") for x in per_sample if x.get("tokens_per_second") is not None]
                row = {
                    "task": task, "prompt_method": spec.display_name, "kv_method": kv_method,
                    "main_metric": metric_name, "metric_direction": metric_dir, "main_score": round(float(main_score), 4),
                    "accuracy": metric_vals.get("accuracy"), "macro_f1": metric_vals.get("macro_f1"),
                    "rouge_1": metric_vals.get("rouge_1"), "rouge_l": metric_vals.get("rouge_l"),
                    "mae": metric_vals.get("mae"), "rmse": metric_vals.get("rmse"),
                    "personalization_gain": "", "compression_drop": 0.0,
                    "avg_prompt_tokens": base._avg(per_sample, "prompt_tokens"),
                    "avg_profile_tokens": base._avg(per_sample, "profile_tokens"),
                    "avg_history_tokens": base._avg(per_sample, "history_tokens"),
                    "latency": base._avg(per_sample, "latency"),
                    "tokens_per_second": round(mean(tps_vals), 4) if tps_vals else None,
                    "peak_memory": max(peak_vals) if peak_vals else None,
                    "run_id": run_id, "output_dir": out_dir,
                }
                write_jsonl(os.path.join(out_dir, "predictions.jsonl"), predictions)
                write_jsonl(os.path.join(out_dir, "per_sample_stats.jsonl"), per_sample)
                write_json(os.path.join(out_dir, "metrics.json"), row)
                write_jsonl(pred_path, predictions)
                write_jsonl(debug_path, debug_rows)
                write_jsonl(flat_debug_path, debug_rows)
                _update_manifest_files(manifest, task, spec.display_name, kv_method, out_dir, pred_path, debug_path)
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
    write_jsonl(os.path.join(ensure_dir(os.path.join(run_root, "debug_kv")), "debug_kv_retention.jsonl"), debug_kv_rows)
    table_rows, table_md = _render_main_table(all_rows)
    write_csv(os.path.join(run_root, "proper_style_prompt_baseline_table.csv"), table_rows, MAIN_TABLE_FIELDS)
    with open(os.path.join(run_root, "proper_style_prompt_baseline_table.md"), "w", encoding="utf-8") as f:
        f.write(table_md)
    manifest_path = os.path.join(run_root, "run_manifest.json")
    _write_summary_notes(os.path.join(run_root, "summary_notes.md"), cfg, all_rows, profile_checks, preflight, manifest_path)
    manifest["status"] = "COMPLETED"
    manifest["num_metric_rows"] = len(all_rows)
    manifest["main_table_csv"] = os.path.join(run_root, "proper_style_prompt_baseline_table.csv")
    manifest["main_table_md"] = os.path.join(run_root, "proper_style_prompt_baseline_table.md")
    write_json(manifest_path, manifest)
    write_json(os.path.join(run_root, "run_status.json"), {
        "run_id": run_id, "status": "COMPLETED", "output_dir": run_root,
        "tasks": cfg.get("tasks"), "prompt_methods": prompt_methods, "kv_methods": kv_methods,
        "num_rows": len(all_rows), "preflight_status": preflight.get("status"),
        "manifest": manifest_path,
    })
    print(f"proper_prompt_baselines_fullkv_main_output={run_root}")


if __name__ == "__main__":
    main()

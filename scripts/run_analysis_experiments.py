"""Run mechanism-analysis experiments for existing KV baselines.

This script does not add or modify KV methods. It orchestrates existing
full_kv, streamingllm_approx, and h2o_shared runs, then aggregates results.
"""
from __future__ import annotations

import argparse
import copy
import csv
import os
import shutil
from typing import Dict, Iterable, List

import yaml

from scripts.analyze_kept_tokens import compute_kept_token_stats
from scripts.analyze_profile_positions import compute_profile_position_stats
from src.evaluation import lamp_eval
from src.utils.io import ensure_dir, read_yaml, timestamp_id, write_json


def parse_args():
    ap = argparse.ArgumentParser(description="Run KV baseline analysis experiments.")
    ap.add_argument("--config", default="configs/profile_length_ablation.yaml")
    ap.add_argument("--run_id", default=None)
    ap.add_argument("--max_samples", type=int, default=None)
    ap.add_argument("--debug_prompt_examples", type=int, default=5)
    return ap.parse_args()


def _write_yaml(path: str, obj: dict) -> None:
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, allow_unicode=True, sort_keys=False)


def _read_metric(run_root: str, selector: str, method: str) -> dict:
    import json

    path = os.path.join(run_root, f"{selector}__{method}", "metrics.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_csv(path: str, rows: Iterable[dict], fields: List[str]) -> None:
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fields})


def _run_eval(config_path: str, run_id: str, method: str, selector: str = "full_profile", max_samples: int | None = None, debug_prompt_examples: int = 0) -> dict:
    argv = [
        "--config", config_path,
        "--method", method,
        "--selector", selector,
        "--run_id", run_id,
        "--debug_prompt_examples", str(debug_prompt_examples),
    ]
    if max_samples is not None:
        argv.extend(["--max_samples", str(max_samples)])
    try:
        return lamp_eval.main(argv)
    finally:
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _tmp_cfg(base_cfg: dict, out_dir: str, name: str, *, profile_tokens=None, kv_method=None, kv_budget=None, recent_size_explicit=None) -> str:
    cfg = copy.deepcopy(base_cfg)
    cfg.setdefault("output", {})["root"] = out_dir
    if profile_tokens is not None:
        cfg.setdefault("prompt", {})["max_profile_tokens"] = int(profile_tokens)
    if kv_method is not None:
        cfg.setdefault("kv", {})["method"] = kv_method
    if kv_budget is not None:
        cfg.setdefault("kv", {})["kv_budget"] = int(kv_budget)
    if recent_size_explicit is not None:
        cfg.setdefault("kv", {})["recent_size_explicit"] = bool(recent_size_explicit)
    path = os.path.join(out_dir, "_configs", f"{name}.yaml")
    _write_yaml(path, cfg)
    return path


def main():
    args = parse_args()
    base_cfg = read_yaml(args.config)
    analysis_cfg = base_cfg.get("analysis", {})
    max_samples = int(args.max_samples or analysis_cfg.get("max_samples") or base_cfg.get("data", {}).get("max_samples", 100))
    run_id = args.run_id or os.environ.get("RUN_ID") or f"analysis_{timestamp_id()}"
    out_root = ensure_dir(os.path.join(base_cfg.get("output", {}).get("root", "outputs"), run_id))
    temp_root = ensure_dir(os.path.join(out_root, "_runs"))

    profile_lengths = [int(x) for x in analysis_cfg.get("profile_lengths", [256, 512, 1024, 2048, 4096])]
    budgets = [int(x) for x in analysis_cfg.get("kv_budgets", [256, 512, 768, 1024, 1536])]
    sink_size = int(analysis_cfg.get("sink_size", base_cfg.get("kv", {}).get("sink_size", 4)))
    heavy_ratio = float(analysis_cfg.get("heavy_ratio", base_cfg.get("kv", {}).get("heavy_ratio", 0.5)))
    recent_ratio = float(analysis_cfg.get("recent_ratio", base_cfg.get("kv", {}).get("recent_ratio", 0.5)))

    effective_cfg = copy.deepcopy(base_cfg)
    effective_cfg.setdefault("data", {})["max_samples"] = max_samples
    effective_cfg["analysis"] = {
        "run_id": run_id,
        "max_samples": max_samples,
        "profile_lengths": profile_lengths,
        "kv_budgets": budgets,
        "sink_size": sink_size,
        "heavy_ratio": heavy_ratio,
        "recent_ratio": recent_ratio,
        "experiments": [
            "profile_length_ablation",
            "streamingllm_budget_ablation",
            "h2o_budget_ablation",
            "profile_position_analysis",
            "kept_token_analysis",
        ],
    }
    _write_yaml(os.path.join(out_root, "run_config.yaml"), effective_cfg)
    shutil.copyfile(args.config, os.path.join(out_root, "config.yaml"))

    profile_rows = []
    for profile_tokens in profile_lengths:
        cfg_path = _tmp_cfg(
            effective_cfg,
            temp_root,
            f"profile_len_{profile_tokens}",
            profile_tokens=profile_tokens,
            kv_method="full_kv",
        )
        sub_run = f"profile_len_{profile_tokens}"
        row = _run_eval(cfg_path, sub_run, "full_kv", max_samples=max_samples, debug_prompt_examples=args.debug_prompt_examples if profile_tokens == profile_lengths[0] else 0)
        metric = _read_metric(os.path.join(temp_root, sub_run), "full_profile", "full_kv")
        profile_rows.append({
            "profile_tokens": profile_tokens,
            "accuracy": metric.get("accuracy"),
            "macro_f1": metric.get("macro_f1"),
            "latency": metric.get("latency"),
            "peak_memory": metric.get("peak_memory"),
        })
    _write_csv(
        os.path.join(out_root, "profile_length_ablation.csv"),
        profile_rows,
        ["profile_tokens", "accuracy", "macro_f1", "latency", "peak_memory"],
    )

    full_ref_cfg = _tmp_cfg(effective_cfg, temp_root, "full_ref_2048", profile_tokens=analysis_cfg.get("base_profile_tokens", 2048), kv_method="full_kv")
    full_ref_run = "full_ref_2048"
    _run_eval(full_ref_cfg, full_ref_run, "full_kv", max_samples=max_samples)
    full_ref = _read_metric(os.path.join(temp_root, full_ref_run), "full_profile", "full_kv")
    full_ref_score = float(full_ref.get("main_score", 0.0))

    streaming_rows = []
    for budget in budgets:
        cfg = copy.deepcopy(effective_cfg)
        cfg.setdefault("prompt", {})["max_profile_tokens"] = int(analysis_cfg.get("base_profile_tokens", 2048))
        cfg.setdefault("kv", {})["method"] = "streamingllm_approx"
        cfg["kv"]["kv_budget"] = budget
        cfg["kv"]["sink_size"] = sink_size
        cfg["kv"]["recent_size"] = max(0, budget - sink_size)
        cfg["kv"]["recent_size_explicit"] = False
        cfg.setdefault("output", {})["root"] = temp_root
        cfg_path = os.path.join(temp_root, "_configs", f"streaming_budget_{budget}.yaml")
        _write_yaml(cfg_path, cfg)
        sub_run = f"streaming_budget_{budget}"
        _run_eval(cfg_path, sub_run, "streamingllm_approx", max_samples=max_samples, debug_prompt_examples=args.debug_prompt_examples if budget == max(budgets) else 0)
        metric = _read_metric(os.path.join(temp_root, sub_run), "full_profile", "streamingllm_approx")
        streaming_rows.append({
            "kv_budget": budget,
            "accuracy": metric.get("accuracy"),
            "macro_f1": metric.get("macro_f1"),
            "compression_ratio": metric.get("compression_ratio"),
            "compression_drop": round(full_ref_score - float(metric.get("main_score", 0.0)), 4),
            "avg_retained_kv_len": metric.get("avg_retained_kv_len"),
        })
    _write_csv(
        os.path.join(out_root, "streamingllm_budget_ablation.csv"),
        streaming_rows,
        ["kv_budget", "accuracy", "macro_f1", "compression_ratio", "compression_drop", "avg_retained_kv_len"],
    )

    h2o_rows = []
    for budget in budgets:
        cfg = copy.deepcopy(effective_cfg)
        cfg.setdefault("prompt", {})["max_profile_tokens"] = int(analysis_cfg.get("base_profile_tokens", 2048))
        cfg.setdefault("kv", {})["method"] = "h2o_shared"
        cfg["kv"]["kv_budget"] = budget
        cfg["kv"]["heavy_ratio"] = heavy_ratio
        cfg["kv"]["recent_ratio"] = recent_ratio
        cfg.setdefault("output", {})["root"] = temp_root
        cfg_path = os.path.join(temp_root, "_configs", f"h2o_budget_{budget}.yaml")
        _write_yaml(cfg_path, cfg)
        sub_run = f"h2o_budget_{budget}"
        _run_eval(cfg_path, sub_run, "h2o_shared", max_samples=max_samples, debug_prompt_examples=args.debug_prompt_examples if budget == max(budgets) else 0)
        metric = _read_metric(os.path.join(temp_root, sub_run), "full_profile", "h2o_shared")
        h2o_rows.append({
            "kv_budget": budget,
            "accuracy": metric.get("accuracy"),
            "macro_f1": metric.get("macro_f1"),
            "compression_ratio": metric.get("compression_ratio"),
            "compression_drop": round(full_ref_score - float(metric.get("main_score", 0.0)), 4),
            "avg_retained_kv_len": metric.get("avg_retained_kv_len"),
        })
    _write_csv(
        os.path.join(out_root, "h2o_budget_ablation.csv"),
        h2o_rows,
        ["kv_budget", "accuracy", "macro_f1", "compression_ratio", "compression_drop", "avg_retained_kv_len"],
    )

    position_cfg = copy.deepcopy(effective_cfg)
    position_cfg.setdefault("prompt", {})["max_profile_tokens"] = int(analysis_cfg.get("base_profile_tokens", 2048))
    position_cfg.setdefault("data", {})["max_samples"] = max_samples
    write_json(os.path.join(out_root, "profile_position_stats.json"), compute_profile_position_stats(position_cfg))

    kept_source = os.path.join(temp_root, f"streaming_budget_{max(budgets)}")
    kept_h2o_source = os.path.join(temp_root, f"h2o_budget_{max(budgets)}")
    combined_debug = os.path.join(out_root, "_kept_debug")
    ensure_dir(combined_debug)
    for name, src_root in [("streamingllm_debug.json", kept_source), ("h2o_debug.json", kept_h2o_source)]:
        src = os.path.join(src_root, name)
        if os.path.exists(src):
            shutil.copyfile(src, os.path.join(combined_debug, name))
    write_json(os.path.join(out_root, "kept_token_stats.json"), compute_kept_token_stats(combined_debug))

    print(f"analysis_output={out_root}")
    print(f"profile_length_ablation={os.path.join(out_root, 'profile_length_ablation.csv')}")
    print(f"streamingllm_budget_ablation={os.path.join(out_root, 'streamingllm_budget_ablation.csv')}")
    print(f"h2o_budget_ablation={os.path.join(out_root, 'h2o_budget_ablation.csv')}")


if __name__ == "__main__":
    main()

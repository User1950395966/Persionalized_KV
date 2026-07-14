"""LaMP evaluation entrypoint for KV-cache compression baselines."""
from __future__ import annotations

import argparse
import os
import shutil
from statistics import mean
from typing import Dict, List, Optional

from src.data.lamp_loader import build_prompt, load_lamp_samples, normalize_task, task_type
from src.evaluation.metrics import classification_metrics, generation_metrics, main_metric, metric_direction, parse_prediction
from src.kv import build_kv_policy, canonical_kv_method
from src.models.hf_lm_wrapper import HFLMWrapper
from src.utils.io import ensure_dir, read_yaml, timestamp_id, write_csv, write_json, write_jsonl
from src.utils.logging import Logger
from src.utils.seed import set_seed


METRIC_FIELDS = [
    "task", "selector", "kv_method", "main_score", "main_metric", "metric_direction", "accuracy", "rouge_l", "mae", "rmse",
    "personalization_gain", "profile_gain", "compression_drop",
    "avg_original_prompt_kv_len", "avg_retained_kv_len", "avg_generated_tokens", "avg_final_cache_len",
    "avg_profile_tokens", "compression_ratio", "latency", "peak_memory",
    "run_id", "model", "macro_f1", "exact_match", "bleu", "tokens_per_second",
    "kv_budget", "effective_kv_budget", "sink_size", "recent_size", "heavy_ratio", "output_dir",
]

COMPRESSED_METHODS = {"window_kv", "streamingllm_approx", "h2o_shared"}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate LaMP KV-cache compression baseline.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--method", default=None, choices=["full_kv", "window_kv", "local_kv", "streamingllm", "streamingllm_approx", "streamingllm_hf_prune", "h2o", "h2o_approx", "h2o_shared"])
    ap.add_argument("--selector", default=None, choices=["no_profile", "full_profile"])
    ap.add_argument("--run_id", default=None)
    ap.add_argument("--max_samples", type=int, default=None)
    ap.add_argument("--debug_prompt_examples", type=int, default=0)
    return ap.parse_args(argv)


def _avg(rows: List[dict], key: str):
    vals = [r.get(key) for r in rows if r.get(key) is not None]
    return round(mean(vals), 4) if vals else None


def _score(task: str, task_kind: str, preds: List[str], golds: List[str]) -> Dict[str, float]:
    pairs = [(p, g) for p, g in zip(preds, golds) if str(g).strip()]
    if not pairs:
        return {}
    p, g = map(list, zip(*pairs))
    if task_kind == "rating_regression" or task == "LaMP-3":
        vals = classification_metrics(p, g, task)
        nums = []
        for pred, gold in zip(p, g):
            try:
                nums.append((float(parse_prediction(pred, task)), float(parse_prediction(gold, task))))
            except Exception:
                pass
        if nums:
            from math import sqrt
            vals["mae"] = round(sum(abs(a - b) for a, b in nums) / len(nums), 4)
            vals["rmse"] = round(sqrt(sum((a - b) ** 2 for a, b in nums) / len(nums)), 4)
        return vals
    return classification_metrics(p, g, task) if task_kind == "classification" else generation_metrics(p, g)


def _read_reference_score(run_root: str, selector: str, kv_method: str, metric_name: str) -> Optional[float]:
    path = os.path.join(run_root, f"{selector}__{kv_method}", "metrics.json")
    if not os.path.exists(path):
        return None
    try:
        import json

        with open(path, "r", encoding="utf-8") as f:
            row = json.load(f)
        val = row.get("main_score", row.get(metric_name))
        return float(val) if val is not None else None
    except Exception:
        return None


def _metric_float(row: dict, key: str) -> Optional[float]:
    val = row.get(key)
    if val in (None, ""):
        return None
    try:
        return float(val)
    except Exception:
        return None


def _apply_reference_metrics(rows: List[dict]) -> None:
    by_key = {(r.get("selector"), r.get("kv_method")): r for r in rows}
    no_score = _metric_float(by_key.get(("no_profile", "full_kv"), {}), "main_score")
    full_score = _metric_float(by_key.get(("full_profile", "full_kv"), {}), "main_score")
    direction = next((r.get("metric_direction") for r in rows if r.get("metric_direction")), "higher_is_better")
    if no_score is not None and full_score is not None:
        profile_gain = round(no_score - full_score, 4) if direction == "lower_is_better" else round(full_score - no_score, 4)
    else:
        profile_gain = ""
    for r in rows:
        score = _metric_float(r, "main_score")
        if score is not None and no_score is not None:
            r["personalization_gain"] = round(no_score - score, 4) if direction == "lower_is_better" else round(score - no_score, 4)
        else:
            r["personalization_gain"] = ""
        r["profile_gain"] = profile_gain
        if r.get("selector") == "full_profile" and r.get("kv_method") in COMPRESSED_METHODS and score is not None and full_score is not None:
            r["compression_drop"] = round(score - full_score, 4) if direction == "lower_is_better" else round(full_score - score, 4)
        else:
            r["compression_drop"] = ""


def _rewrite_metrics_csv(path: str, row: dict) -> None:
    existing = []
    if os.path.exists(path):
        import csv

        with open(path, "r", newline="", encoding="utf-8") as f:
            existing = list(csv.DictReader(f))
    key = (row["selector"], row["kv_method"])
    existing = [r for r in existing if (r.get("selector"), r.get("kv_method")) != key]
    existing.append(row)
    _apply_reference_metrics(existing)
    write_csv(path, existing, METRIC_FIELDS)


def _write_prompt_examples(
    run_root: str,
    task: str,
    selector: str,
    method: str,
    samples: List[dict],
    predictions: List[dict],
    model: HFLMWrapper,
    max_profile_tokens: int,
    count: int,
) -> None:
    if count <= 0:
        return
    out_dir = ensure_dir(os.path.join(run_root, "prompt_examples", f"{selector}__{method}"))
    rows = []
    by_id = {p.get("id"): p for p in predictions}
    for sample in samples[:count]:
        no_prompt = build_prompt(sample, task, max_profile_tokens, selector="no_profile")
        full_prompt = build_prompt(sample, task, max_profile_tokens, selector="full_profile")
        pred = by_id.get(sample.get("id"), {})
        raw = pred.get("prediction", "")
        row = {
            "id": sample.get("id"),
            "gold_label": sample.get("target", ""),
            "model_output": raw,
            "parsed_prediction": parse_prediction(raw, task),
            "profile_token_count": model.profile_token_count(full_prompt),
            "no_profile_total_input_token_count": model.count_prompt_tokens(no_prompt),
            "full_profile_total_input_token_count": model.count_prompt_tokens(full_prompt),
            "no_profile_prompt": no_prompt,
            "full_profile_prompt": full_prompt,
        }
        rows.append(row)
        write_json(os.path.join(out_dir, f"{sample.get('id')}.json"), row)
    write_json(os.path.join(out_dir, "prompt_examples.json"), rows)


def _write_policy_debug(run_root: str, method: str, policy_debug_rows: List[dict]) -> None:
    if not policy_debug_rows:
        return
    if method == "streamingllm_approx":
        write_json(os.path.join(run_root, "streamingllm_debug.json"), {"records": policy_debug_rows})
    if method == "h2o_shared":
        write_json(os.path.join(run_root, "h2o_debug.json"), {"records": policy_debug_rows})


def _write_effective_config(path: str, cfg: dict) -> None:
    import yaml

    ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


def main(argv=None):
    args = parse_args(argv)
    cfg = read_yaml(args.config)
    if args.method:
        cfg.setdefault("kv", {})["method"] = args.method
    if args.selector:
        cfg.setdefault("prompt", {})["selector"] = args.selector
    if args.max_samples is not None:
        cfg.setdefault("data", {})["max_samples"] = args.max_samples

    run_id = args.run_id or os.environ.get("RUN_ID") or timestamp_id()
    method = canonical_kv_method(cfg.get("kv", {}).get("method", "h2o_shared"))
    selector = cfg.get("prompt", {}).get("selector", "full_profile")
    cfg.setdefault("kv", {})["method"] = method
    cfg.setdefault("prompt", {})["selector"] = selector
    out_root = cfg.get("output", {}).get("root", "outputs")
    run_root = ensure_dir(os.path.join(out_root, run_id))
    exp_name = f"{selector}__{method}"
    out_dir = ensure_dir(os.path.join(run_root, exp_name))
    logger = Logger(os.path.join(run_root, "logs.txt"))
    set_seed(int(cfg.get("runtime", {}).get("seed", 42)))

    task = normalize_task(cfg.get("data", {}).get("task", "LaMP-2"))
    task_kind = task_type(task)
    logger.log(f"task={task} selector={selector} method={method} output_dir={out_dir}")
    logger.log(f"kv_config={cfg.get('kv', {})}")

    samples = load_lamp_samples(cfg.get("data", {}))
    model = HFLMWrapper(cfg.get("model", {}))

    predictions = []
    per_sample = []
    policy_debug_rows = []
    log_interval = int(cfg.get("runtime", {}).get("log_interval", 10) or 10)
    max_profile_tokens = int(cfg.get("prompt", {}).get("max_profile_tokens", 2048))

    for i, sample in enumerate(samples, start=1):
        policy = build_kv_policy(method, cfg.get("kv", {}))
        prompt = build_prompt(sample, task, max_profile_tokens, selector=selector)
        pred, stats = model.generate_with_policy(prompt, policy)
        parsed = parse_prediction(pred, task) if task_kind in {"classification", "rating_regression"} else pred
        predictions.append({
            "id": sample.get("id"),
            "user_id": sample.get("user_id"),
            "task": task,
            "selector": selector,
            "kv_method": method,
            "prediction": pred,
            "parsed_prediction": parsed,
            "target": sample.get("target", ""),
        })
        effective_budget = stats.get("effective_kv_budget", stats.get("kv_budget"))
        per_sample.append({
            "id": sample.get("id"),
            "user_id": sample.get("user_id"),
            "task": task,
            "selector": selector,
            "kv_method": method,
            "original_prompt_kv_len": stats.get("original_prompt_kv_len"),
            "original_seq_len": stats.get("original_prompt_kv_len"),
            "retained_kv_len": stats.get("retained_prompt_kv_len"),
            "final_cache_len": stats.get("final_cache_len"),
            "generated_tokens": stats.get("generated_tokens"),
            "compression_ratio": stats.get("compression_ratio"),
            "kv_budget": stats.get("kv_budget"),
            "effective_kv_budget": effective_budget,
            "sink_size": stats.get("sink_size", cfg.get("kv", {}).get("sink_size")),
            "recent_size": stats.get("recent_size", cfg.get("kv", {}).get("recent_size")),
            "heavy_ratio": cfg.get("kv", {}).get("heavy_ratio"),
            "profile_tokens": stats.get("profile_tokens"),
            "layer_budget": None,
            "latency": stats.get("latency"),
            "peak_memory": stats.get("peak_memory"),
            "tokens_per_second": stats.get("tokens_per_second"),
        })
        if getattr(policy, "last_debug", None):
            dbg = dict(policy.last_debug)
            dbg.update({
                "sample_id": sample.get("id"),
                "sample_index": i,
                "step": stats.get("generated_tokens"),
                "selector": selector,
                "kv_method": method,
            })
            policy_debug_rows.append(dbg)
        if i % log_interval == 0 or i == len(samples):
            logger.log(f"progress {i}/{len(samples)}")

    preds = [r["prediction"] for r in predictions]
    golds = [r["target"] for r in predictions]
    metric_vals = _score(task, task_kind, preds, golds)
    mm = main_metric(task_kind)
    metric_dir = metric_direction(mm)
    main_score = metric_vals.get(mm, 0.0)
    peak_vals = [x.get("peak_memory") for x in per_sample if x.get("peak_memory") is not None]
    tps_vals = [x.get("tokens_per_second") for x in per_sample if x.get("tokens_per_second") is not None]
    no_score = _read_reference_score(run_root, "no_profile", "full_kv", mm)
    full_score = _read_reference_score(run_root, "full_profile", "full_kv", mm)
    if no_score is not None and full_score is not None:
        profile_gain = round(no_score - full_score, 4) if metric_dir == "lower_is_better" else round(full_score - no_score, 4)
    else:
        profile_gain = ""
    compression_drop = ""
    if selector == "full_profile" and method in COMPRESSED_METHODS and full_score is not None:
        compression_drop = round(main_score - full_score, 4) if metric_dir == "lower_is_better" else round(full_score - main_score, 4)
    row = {
        "task": task,
        "selector": selector,
        "kv_method": method,
        "main_score": round(main_score, 4),
        "main_metric": mm,
        "metric_direction": metric_dir,
        "accuracy": metric_vals.get("accuracy"),
        "rouge_l": metric_vals.get("rouge_l"),
        "mae": metric_vals.get("mae"),
        "rmse": metric_vals.get("rmse"),
        "personalization_gain": (round(no_score - main_score, 4) if metric_dir == "lower_is_better" else round(main_score - no_score, 4)) if no_score is not None else "",
        "profile_gain": profile_gain,
        "compression_drop": compression_drop,
        "avg_original_prompt_kv_len": _avg(per_sample, "original_prompt_kv_len"),
        "avg_retained_kv_len": _avg(per_sample, "retained_kv_len"),
        "avg_generated_tokens": _avg(per_sample, "generated_tokens"),
        "avg_final_cache_len": _avg(per_sample, "final_cache_len"),
        "avg_profile_tokens": _avg(per_sample, "profile_tokens"),
        "compression_ratio": _avg(per_sample, "compression_ratio"),
        "latency": _avg(per_sample, "latency"),
        "peak_memory": max(peak_vals) if peak_vals else None,
        "run_id": run_id,
        "model": cfg.get("model", {}).get("path", ""),
        "macro_f1": metric_vals.get("macro_f1"),
        "exact_match": metric_vals.get("exact_match"),
        "bleu": metric_vals.get("bleu"),
        "tokens_per_second": round(mean(tps_vals), 4) if tps_vals else None,
        "kv_budget": cfg.get("kv", {}).get("kv_budget"),
        "effective_kv_budget": _avg(per_sample, "effective_kv_budget"),
        "sink_size": _avg(per_sample, "sink_size"),
        "recent_size": _avg(per_sample, "recent_size"),
        "heavy_ratio": cfg.get("kv", {}).get("heavy_ratio"),
        "output_dir": out_dir,
    }

    config_copy = os.path.join(run_root, "config.yaml")
    if not os.path.exists(config_copy):
        shutil.copyfile(args.config, config_copy)
    root_run_config = os.path.join(run_root, "run_config.yaml")
    if not os.path.exists(root_run_config):
        _write_effective_config(root_run_config, cfg)
    _write_effective_config(os.path.join(out_dir, "run_config.yaml"), cfg)

    write_jsonl(os.path.join(out_dir, "predictions.jsonl"), predictions)
    write_jsonl(os.path.join(out_dir, "per_sample_stats.jsonl"), per_sample)
    write_json(os.path.join(out_dir, "metrics.json"), row)
    _write_policy_debug(run_root, method, policy_debug_rows)
    _write_prompt_examples(
        run_root,
        task,
        selector,
        method,
        samples,
        predictions,
        model,
        max_profile_tokens,
        args.debug_prompt_examples,
    )

    import json

    with open(os.path.join(run_root, "predictions.jsonl"), "a", encoding="utf-8") as f:
        for r in predictions:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(run_root, "per_sample_stats.jsonl"), "a", encoding="utf-8") as f:
        for r in per_sample:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _rewrite_metrics_csv(os.path.join(run_root, "metrics.csv"), row)
    logger.log(f"metrics={row}")
    return row


if __name__ == "__main__":
    main()

"""Run PROPER-style prompt baseline full_kv sanity.

Launched by scripts/submit_proper_prompt_baselines_fullkv_sanity.sh only.
This runner intentionally uses full_kv only and excludes pag_rag.
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
from math import sqrt
from statistics import mean
from typing import Dict, List, Optional

from src.data.lamp_loader import load_lamp_samples, normalize_task, task_type
from src.evaluation.metrics import classification_metrics, generation_metrics, main_metric, metric_direction, normalize_text, parse_prediction
from src.kv import build_kv_policy, canonical_kv_method
from src.models.hf_lm_wrapper import HFLMWrapper
from src.prompt_baselines.debug_utils import kv_retention_row, write_profile_cache_summary
from src.prompt_baselines.profile_generation import generate_profiles
from src.prompt_baselines.prompt_baseline_registry import build_prompt, resolve_prompt_method
from src.prompt_baselines.prompt_templates import detect_lamp2_label_space, task_instruction
from src.utils.io import ensure_dir, read_json, read_yaml, timestamp_id, write_csv, write_json, write_jsonl
from src.utils.logging import Logger
from src.utils.seed import set_seed

METRIC_FIELDS = [
    "task", "prompt_method", "kv_method", "main_metric", "metric_direction", "main_score",
    "accuracy", "macro_f1", "rouge_1", "rouge_l", "mae", "rmse", "personalization_gain",
    "compression_drop", "avg_prompt_tokens", "avg_profile_tokens", "avg_history_tokens", "latency",
    "tokens_per_second", "peak_memory", "run_id", "output_dir",
]

TASK_LABELS = {
    "LaMP-1": "LaMP-1: Personalized Citation Identification",
    "LaMP-2": "LaMP-2: Local Article/News Category Classification",
    "LaMP-3": "LaMP-3: Personalized Product Rating",
    "LaMP-4": "LaMP-4: Personalized News Headline Generation",
    "LaMP-5": "LaMP-5: Personalized Scholarly Title Generation",
    "LaMP-7": "LaMP-7: Personalized Tweet Paraphrasing",
}

TABLE_METRICS = {
    "LaMP-1": [("accuracy", "Acc ↑"), ("macro_f1", "F1 ↑")],
    "LaMP-2": [("accuracy", "Acc ↑"), ("macro_f1", "F1 ↑")],
    "LaMP-3": [("mae", "MAE ↓"), ("rmse", "RMSE ↓")],
    "LaMP-4": [("rouge_1", "R-1 ↑"), ("rouge_l", "R-L ↑")],
    "LaMP-5": [("rouge_1", "R-1 ↑"), ("rouge_l", "R-L ↑")],
    "LaMP-7": [("rouge_1", "R-1 ↑"), ("rouge_l", "R-L ↑")],
}

DISPLAY_METHOD = {
    "no_profile": "no_profile",
    "icl_recent": "ICL",
    "rag": "RAG",
    "pag": "PAG",
}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Run full_kv PROPER-style prompt baseline sanity.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--run_id", default=None)
    return ap.parse_args(argv)


def _latest_dir(pattern: str) -> Optional[str]:
    paths = [p for p in glob.glob(pattern) if os.path.isdir(p)]
    return sorted(paths)[-1] if paths else None


def _as_model_cfg(cfg: dict) -> dict:
    model = cfg.get("model")
    out = dict(model) if isinstance(model, dict) else {"path": model}
    for key in ("dtype", "device", "device_map", "max_new_tokens", "temperature", "top_p", "do_sample", "attn_implementation"):
        if key in cfg:
            out[key] = cfg[key]
    out.setdefault("dtype", "bfloat16")
    out.setdefault("device", "cuda")
    out.setdefault("max_new_tokens", 32)
    out.setdefault("temperature", 0.0)
    out.setdefault("top_p", 1.0)
    out.setdefault("do_sample", False)
    out.setdefault("attn_implementation", "eager")
    return out


def _prompt_cfg(cfg: dict, task: str) -> dict:
    keys = [
        "icl_k", "icl_strategy", "rag_k", "retriever", "use_profile_cache", "profile_model",
        "profile_max_new_tokens", "profile_history_tokens", "pag_history_mode", "max_profile_tokens",
        "max_history_tokens", "lamp2_label_space", "profile_style", "profile_method",
        "proper_style_pag_k", "proper_style_pag_retrieval_k", "proper_style_pag_history_tokens",
        "max_retrieved_history_tokens",
    ]
    out = {k: cfg[k] for k in keys if k in cfg}
    out["seed"] = int(cfg.get("seed", 42) or 42)
    out.setdefault("icl_strategy", "recent")
    out.setdefault("pag_history_mode", "truncated")
    out.setdefault("model_path", cfg.get("model") if isinstance(cfg.get("model"), str) else cfg.get("model", {}).get("path"))
    out.setdefault("dtype", cfg.get("dtype", "bfloat16"))
    out.setdefault("device", cfg.get("device", "cuda"))
    out.setdefault("attn_implementation", cfg.get("attn_implementation", "eager"))
    cache_root = cfg.get("profile_cache_root")
    if cache_root:
        out["profile_cache_path"] = os.path.abspath(os.path.join(str(cache_root), normalize_task(task), "user_profiles.jsonl"))
    return out


def _avg(rows: List[dict], key: str):
    vals = [r.get(key) for r in rows if r.get(key) not in (None, "")]
    return round(mean(vals), 4) if vals else None


def _plain_token_count(model: HFLMWrapper, text: str) -> int:
    if not text:
        return 0
    return int(len(model.tokenizer(text, add_special_tokens=False).get("input_ids", [])))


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
            vals["mae"] = round(sum(abs(a - b) for a, b in nums) / len(nums), 4)
            vals["rmse"] = round(sqrt(sum((a - b) ** 2 for a, b in nums) / len(nums)), 4)
        return vals
    if task_kind == "classification":
        return classification_metrics(p, g, task)
    vals = generation_metrics(p, g)
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
        rouge = [scorer.score(gold, pred) for pred, gold in zip(p, g)]
        vals["rouge_1"] = round(sum(x["rouge1"].fmeasure for x in rouge) / max(1, len(rouge)), 4)
        vals["rouge_l"] = round(sum(x["rougeL"].fmeasure for x in rouge) / max(1, len(rouge)), 4)
    except Exception:
        vals.setdefault("rouge_1", vals.get("rouge_l"))
    vals.setdefault("exact_match", round(sum(int(normalize_text(pred) == normalize_text(gold)) for pred, gold in zip(p, g)) / max(1, len(g)), 4))
    return vals


def _gold_leak(task: str, instruction: str, target: str) -> tuple[bool, bool]:
    target = str(target or "").strip()
    if not target:
        return False, False
    low = instruction.lower()
    if task == "LaMP-1" and target in {"[1]", "[2]", "[3]", "[4]"}:
        appears_as_candidate = bool(__import__("re").search(rf"^\s*{__import__('re').escape(target)}\s*:", instruction, flags=__import__("re").MULTILINE))
        return False, appears_as_candidate
    if task == "LaMP-2" and target.lower() in low:
        return False, True
    if task == "LaMP-3" and target in {"1", "2", "3", "4", "5"}:
        return False, True
    return target.lower() in low, False


def _preflight(cfg: dict) -> dict:
    checks = []
    def add(name, ok, note=""):
        checks.append({"name": name, "status": "PASS" if ok else "FAIL", "note": note})

    kv_methods = [canonical_kv_method(x) for x in cfg.get("kv_methods", [])]
    prompt_methods = list(cfg.get("prompt_methods", []))
    add("kv_methods_only_full_kv", kv_methods == ["full_kv"], str(kv_methods))
    add("prompt_methods_no_pag_rag", "pag_rag" not in prompt_methods and set(prompt_methods) >= {"no_profile", "icl_recent", "rag", "pag"}, str(prompt_methods))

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
        s2 = load_lamp_samples({"task": "LaMP-2", "split": cfg.get("split", "dev"), "split_type": cfg.get("split_type", "user"), "data_root": cfg.get("data_root", os.environ.get("DATA_ROOT", "data")), "max_samples": 1})[0]
        instr2 = task_instruction("LaMP-2", s2, {"lamp2_label_space": cfg.get("lamp2_label_space", "auto")})
        add("lamp2_not_movie_prompt", "which tag does this movie" not in instr2.lower() and detect_lamp2_label_space(s2, {"lamp2_label_space": "auto"}) == "news_categories", instr2[:160])
    except Exception as exc:
        add("lamp2_not_movie_prompt", False, repr(exc))

    add("lamp3_main_metric_mae", main_metric(task_type("LaMP-3")) == "mae" and metric_direction("mae") == "lower_is_better")
    try:
        s7 = load_lamp_samples({"task": "LaMP-7", "split": cfg.get("split", "dev"), "split_type": cfg.get("split_type", "user"), "data_root": cfg.get("data_root", os.environ.get("DATA_ROOT", "data")), "max_samples": 1})[0]
        instr7 = task_instruction("LaMP-7", s7, {})
        add("lamp7_not_next_tweet", "next tweet" not in instr7.lower() and "rewrite" in instr7.lower(), instr7[:160])
    except Exception as exc:
        add("lamp7_not_next_tweet", False, repr(exc))
    return {"status": "PASS" if all(c["status"] == "PASS" for c in checks) else "FAIL", "checks": checks}


def _apply_personalization_gain(rows: List[dict]) -> None:
    by_task = {}
    for row in rows:
        by_task.setdefault(row["task"], []).append(row)
    for task, vals in by_task.items():
        no = next((r for r in vals if r["prompt_method"] == "no_profile" and r["kv_method"] == "full_kv"), None)
        base = float(no.get("main_score")) if no else None
        for row in vals:
            if base is None:
                row["personalization_gain"] = ""
            elif row["metric_direction"] == "lower_is_better":
                row["personalization_gain"] = round(base - float(row["main_score"]), 4)
            else:
                row["personalization_gain"] = round(float(row["main_score"]) - base, 4)
            if row["prompt_method"] == "no_profile":
                row["personalization_gain"] = 0.0
            row["compression_drop"] = 0.0


def _render_table(rows: List[dict]) -> tuple[List[dict], str]:
    by = {(r["task"], r["prompt_method"]): r for r in rows}
    csv_rows = []
    md = [
        "# PROPER-style Prompt Baseline Full-KV Sanity Table",
        "",
        "| Task | Metric | no_profile | ICL | RAG | PAG |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for task in ["LaMP-1", "LaMP-2", "LaMP-3", "LaMP-4", "LaMP-5", "LaMP-7"]:
        for metric_key, metric_label in TABLE_METRICS[task]:
            row = {"task": TASK_LABELS[task], "metric": metric_label}
            vals = []
            for method, col in [("no_profile", "no_profile"), ("icl_recent", "ICL"), ("rag", "RAG"), ("pag", "PAG")]:
                val = by.get((task, method), {}).get(metric_key)
                row[col] = val
                vals.append("" if val in (None, "") else f"{float(val):.4f}")
            csv_rows.append(row)
            md.append(f"| {TASK_LABELS[task]} | {metric_label} | {vals[0]} | {vals[1]} | {vals[2]} | {vals[3]} |")
    return csv_rows, "\n".join(md) + "\n"


def _write_summary_notes(path: str, cfg: dict, rows: List[dict], profile_checks: dict, preflight: dict) -> None:
    lines = [
        "# PROPER-style Prompt Baseline Full-KV Sanity Summary",
        "",
        f"tasks: {', '.join(cfg.get('tasks', []))}",
        f"prompt_methods: {', '.join(cfg.get('prompt_methods', []))}",
        f"kv_methods: {', '.join(cfg.get('kv_methods', []))}",
        "LaMP-2 naming: LaMP-2: Local Article/News Category Classification; do not compare absolute scores to PROPER LaMP-2M movie-tagging.",
        "LaMP-3 main metric: mae, lower_is_better.",
        "LaMP-1 history: author historical papers, not historical citation decisions.",
        "pag_rag is excluded from this main-table sanity run.",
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


def main(argv=None):
    args = parse_args(argv)
    cfg = read_yaml(args.config)
    run_id = args.run_id or os.environ.get("RUN_ID") or timestamp_id()
    run_root = ensure_dir(f"{cfg.get('output_root', 'outputs/proper_prompt_baselines_fullkv_sanity')}_{run_id}")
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
        raise SystemExit("Preflight failed; not running full_kv sanity.")

    set_seed(int(cfg.get("seed", 42) or 42))
    if not os.path.exists(os.path.join(run_root, "config.yaml")):
        shutil.copyfile(args.config, os.path.join(run_root, "config.yaml"))
    logger = Logger(os.path.join(run_root, "logs.txt"))
    logger.log(f"run_id={run_id} output_dir={run_root}")
    model = HFLMWrapper(_as_model_cfg(cfg))
    prompt_methods = list(cfg.get("prompt_methods") or ["no_profile", "icl_recent", "rag", "pag"])
    specs = [resolve_prompt_method(x, cfg) for x in prompt_methods]
    kv_methods = [canonical_kv_method(x) for x in cfg.get("kv_methods", ["full_kv"])]
    all_rows: List[dict] = []
    profile_checks: Dict[str, dict] = {}
    debug_kv_rows: List[dict] = []
    debug_samples = int(cfg.get("debug_samples_per_method", 5) or 5)

    for task_raw in cfg.get("tasks", []):
        task = normalize_task(task_raw)
        task_dir = ensure_dir(os.path.join(run_root, task))
        logger.log(f"task={task} loading samples")
        samples = load_lamp_samples({
            "task": task,
            "split": cfg.get("split", "dev"),
            "split_type": cfg.get("split_type", "user"),
            "data_root": cfg.get("data_root", os.environ.get("DATA_ROOT", "data")),
            "max_samples": int(cfg.get("max_samples", 100) or 100),
        })
        task_kind = task_type(task)
        metric_name = main_metric(task_kind)
        metric_dir = metric_direction(metric_name)
        prompt_cfg = _prompt_cfg(cfg, task)
        profiles = {}
        profile_path = ""
        if any(spec.method == "pag" for spec in specs):
            profiles, profile_path = generate_profiles(samples, task, prompt_cfg, run_root, model=model)
            out_check = os.path.join(task_dir, "profile_cache_check.json")
            check = write_profile_cache_summary(profile_path, task, out_check, tokenizer=model.tokenizer)
            check["profile_cache_path"] = profile_path
            profile_checks[task] = check
        for spec in specs:
            for kv_method in kv_methods:
                out_dir = ensure_dir(os.path.join(task_dir, f"{spec.display_name}__{kv_method}"))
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
                    profile_tokens = _plain_token_count(model, build.get("profile", ""))
                    history_tokens = _plain_token_count(model, build.get("history_text", ""))
                    predictions.append({
                        "id": sample.get("id"), "user_id": sample.get("user_id"), "task": task,
                        "prompt_method": spec.display_name, "kv_method": kv_method,
                        "prediction": pred, "parsed_prediction": parsed, "target": sample.get("target", ""),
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
                        leak, gold_candidate = _gold_leak(task, instruction, sample.get("target", ""))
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
                        })
                    if i % 10 == 0 or i == len(samples):
                        logger.log(f"{task} {spec.display_name}__{kv_method} progress {i}/{len(samples)}")
                preds = [r["prediction"] for r in predictions]
                golds = [r["target"] for r in predictions]
                metric_vals = _score(task, task_kind, preds, golds)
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
                    "avg_prompt_tokens": _avg(per_sample, "prompt_tokens"),
                    "avg_profile_tokens": _avg(per_sample, "profile_tokens"),
                    "avg_history_tokens": _avg(per_sample, "history_tokens"),
                    "latency": _avg(per_sample, "latency"),
                    "tokens_per_second": round(mean(tps_vals), 4) if tps_vals else None,
                    "peak_memory": max(peak_vals) if peak_vals else None,
                    "run_id": run_id, "output_dir": out_dir,
                }
                write_jsonl(os.path.join(out_dir, "predictions.jsonl"), predictions)
                write_jsonl(os.path.join(out_dir, "per_sample_stats.jsonl"), per_sample)
                write_json(os.path.join(out_dir, "metrics.json"), row)
                pred_dir = ensure_dir(os.path.join(run_root, "predictions", task))
                write_jsonl(os.path.join(pred_dir, f"{spec.display_name}__{kv_method}.jsonl"), predictions)
                dbg_dir = ensure_dir(os.path.join(run_root, "debug_prompts", task))
                write_jsonl(os.path.join(dbg_dir, f"{spec.display_name}__{kv_method}_examples.jsonl"), debug_rows)
                all_rows.append(row)
        task_rows = [r for r in all_rows if r["task"] == task]
        _apply_personalization_gain(task_rows)
        write_csv(os.path.join(task_dir, "metrics.csv"), task_rows, METRIC_FIELDS)
        write_csv(os.path.join(task_dir, "summary.csv"), task_rows, METRIC_FIELDS)

    _apply_personalization_gain(all_rows)
    for row in all_rows:
        write_json(os.path.join(row["output_dir"], "metrics.json"), row)
    write_csv(os.path.join(run_root, "metrics.csv"), all_rows, METRIC_FIELDS)
    write_csv(os.path.join(run_root, "summary.csv"), all_rows, METRIC_FIELDS)
    write_json(os.path.join(run_root, "profile_cache_check.json"), profile_checks)
    write_jsonl(os.path.join(ensure_dir(os.path.join(run_root, "debug_kv")), "debug_kv_retention.jsonl"), debug_kv_rows)
    table_rows, table_md = _render_table(all_rows)
    write_csv(os.path.join(run_root, "proper_style_prompt_baseline_table.csv"), table_rows, ["task", "metric", "no_profile", "ICL", "RAG", "PAG"])
    with open(os.path.join(run_root, "proper_style_prompt_baseline_table.md"), "w", encoding="utf-8") as f:
        f.write(table_md)
    _write_summary_notes(os.path.join(run_root, "summary_notes.md"), cfg, all_rows, profile_checks, preflight)
    write_json(os.path.join(run_root, "run_status.json"), {
        "run_id": run_id, "status": "COMPLETED", "output_dir": run_root,
        "tasks": cfg.get("tasks"), "prompt_methods": prompt_methods, "kv_methods": kv_methods,
        "num_rows": len(all_rows), "preflight_status": preflight.get("status"),
    })
    print(f"proper_prompt_baselines_fullkv_output={run_root}")


if __name__ == "__main__":
    main()

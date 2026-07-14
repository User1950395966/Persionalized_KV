"""Slurm-launched matrix runner for prompt baselines x KV compression."""
from __future__ import annotations

import argparse
import os
import shutil
from math import sqrt
from statistics import mean
from typing import Dict, List, Optional

from src.data.lamp_loader import load_lamp_samples, normalize_task, task_type
from src.evaluation.metrics import classification_metrics, generation_metrics, main_metric, metric_direction, normalize_text, parse_prediction
from src.kv import build_kv_policy, canonical_kv_method
from src.models.hf_lm_wrapper import HFLMWrapper
from src.prompt_baselines.debug_utils import apply_debug_summary, kv_retention_row, write_profile_cache_summary
from src.prompt_baselines.profile_generation import generate_profiles
from src.prompt_baselines.prompt_baseline_registry import PromptMethodSpec, build_prompt, resolve_prompt_method
from src.utils.io import ensure_dir, read_yaml, timestamp_id, write_csv, write_json, write_jsonl
from src.utils.logging import Logger
from src.utils.seed import set_seed


METRIC_FIELDS = [
    "task",
    "prompt_method",
    "kv_method",
    "main_score",
    "main_metric",
    "metric_direction",
    "accuracy",
    "macro_f1",
    "rouge_1",
    "rouge_l",
    "mae",
    "rmse",
    "personalization_gain",
    "compression_drop",
    "avg_prompt_tokens",
    "avg_profile_tokens",
    "avg_history_tokens",
    "avg_original_prompt_kv_len",
    "avg_retained_kv_len",
    "compression_ratio",
    "compression_triggered",
    "compression_status",
    "avg_compression_ratio",
    "avg_retention_drop_tokens",
    "instruction_tail_check_pass_rate",
    "query_tail_check_pass_rate",
    "tail_retention_pass_rate",
    "compression_trigger_rate",
    "kv_memory_note",
    "latency",
    "tokens_per_second",
    "peak_memory",
    "run_id",
    "output_dir",
]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Run prompt baseline x KV compression matrix.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--run_id", default=None)
    ap.add_argument("--prompt_methods", nargs="*", default=None)
    ap.add_argument("--kv_methods", nargs="*", default=None)
    ap.add_argument("--max_samples", type=int, default=None)
    return ap.parse_args(argv)


def _as_dict(value, path_key: str = "path") -> dict:
    if isinstance(value, dict):
        return dict(value)
    if value:
        return {path_key: value}
    return {}


def _section(cfg: dict, name: str) -> dict:
    value = cfg.get(name, {})
    return dict(value) if isinstance(value, dict) else {}


def _normalized_sections(cfg: dict, args) -> tuple[dict, dict, dict, dict, dict]:
    model = _as_dict(cfg.get("model"), path_key="path")
    for key in ("dtype", "device", "device_map", "max_new_tokens", "temperature", "top_p", "do_sample", "attn_implementation"):
        if key in cfg and key not in model:
            model[key] = cfg[key]
    model.setdefault("dtype", "bfloat16")
    model.setdefault("device", "cuda")
    model.setdefault("max_new_tokens", 16)
    model.setdefault("temperature", 0.0)
    model.setdefault("top_p", 1.0)
    model.setdefault("do_sample", False)
    model.setdefault("attn_implementation", "eager")

    data = _section(cfg, "data")
    for key in ("task", "split", "split_type", "input_path", "data_root", "data_dir", "max_samples"):
        if key in cfg:
            data[key] = cfg[key]
    if args.max_samples is not None:
        data["max_samples"] = args.max_samples

    prompt = _section(cfg, "prompt")
    for key in (
        "icl_k",
        "icl_strategy",
        "rag_k",
        "retriever",
        "profile_cache_path",
        "profile_model",
        "profile_max_new_tokens",
        "use_profile_cache",
        "pag_history_mode",
        "max_profile_tokens",
        "max_history_tokens",
        "profile_history_tokens",
        "lamp2_label_space",
    ):
        if key in cfg:
            prompt[key] = cfg[key]
    prompt["seed"] = int(_section(cfg, "runtime").get("seed", cfg.get("seed", 42)) or 42)
    prompt.setdefault("profile_model", model.get("path"))
    prompt.setdefault("model_path", model.get("path"))
    prompt.setdefault("dtype", model.get("dtype"))
    prompt.setdefault("device", model.get("device"))
    prompt.setdefault("attn_implementation", model.get("attn_implementation"))

    kv = _section(cfg, "kv")
    for key in ("kv_budget", "sink_size", "recent_size", "recent_size_explicit", "heavy_ratio", "recent_ratio"):
        if key in cfg:
            kv[key] = cfg[key]
    kv.setdefault("kv_budget", 1024)
    kv.setdefault("sink_size", 4)
    kv.setdefault("heavy_ratio", 0.5)
    kv.setdefault("recent_ratio", 0.5)

    runtime = _section(cfg, "runtime")
    for key in ("seed", "log_interval"):
        if key in cfg:
            runtime[key] = cfg[key]
    for key in ("debug_kv_retention", "debug_prompt", "run_name"):
        if key in cfg:
            runtime[key] = cfg[key]
    runtime.setdefault("seed", 42)
    runtime.setdefault("log_interval", 10)
    runtime.setdefault("debug_kv_retention", bool(cfg.get("debug_kv_retention", False)))
    runtime.setdefault("debug_prompt", bool(cfg.get("debug_prompt", False)))
    return model, data, prompt, kv, runtime


def _prompt_methods(cfg: dict, args) -> List[str]:
    if args.prompt_methods:
        return args.prompt_methods
    return list(cfg.get("prompt_methods") or _section(cfg, "prompt").get("prompt_methods") or ["no_profile"])


def _kv_methods(cfg: dict, args) -> List[str]:
    if args.kv_methods:
        return args.kv_methods
    return list(cfg.get("kv_methods") or _section(cfg, "kv").get("methods") or ["full_kv"])


def _prompt_specs(cfg: dict, prompt_cfg: dict, args) -> List[PromptMethodSpec]:
    methods = _prompt_methods(cfg, args)
    k_values = cfg.get("k_values") or _section(cfg, "prompt").get("k_values") or []
    if not k_values:
        return [resolve_prompt_method(x, prompt_cfg) for x in methods]
    specs: List[PromptMethodSpec] = []
    for method_name in methods:
        base = resolve_prompt_method(method_name, prompt_cfg)
        if base.method not in {"icl", "rag", "pag_rag"}:
            specs.append(base)
            continue
        for raw_k in k_values:
            k = int(raw_k)
            overrides = dict(base.overrides)
            if base.method == "icl":
                overrides["icl_k"] = k
            else:
                overrides["rag_k"] = k
            specs.append(PromptMethodSpec(base.raw_name, base.method, f"{base.display_name}_k{k}", overrides))
    return specs


def _debug_kv_path(task_root: str) -> str:
    return os.path.join(ensure_dir(os.path.join(task_root, "debug_kv")), "debug_kv_retention.jsonl")


def _run_root(cfg: dict, run_id: str) -> str:
    output = _section(cfg, "output")
    root = output.get("root", cfg.get("output_root", "outputs"))
    prefix = output.get("prefix", cfg.get("output_prefix", cfg.get("run_name", "prompt_kv")))
    return ensure_dir(os.path.join(root, f"{prefix}_{run_id}"))


def _write_yaml(path: str, obj: dict) -> None:
    import yaml

    ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, allow_unicode=True, sort_keys=False)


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
    if "exact_match" not in vals:
        vals["exact_match"] = round(
            sum(int(normalize_text(pred) == normalize_text(gold)) for pred, gold in zip(p, g)) / max(1, len(g)),
            4,
        )
    return vals


def _apply_relative_metrics(rows: List[dict]) -> None:
    score_by_key = {(r["prompt_method"], r["kv_method"]): r.get("main_score") for r in rows}
    no_full = score_by_key.get(("no_profile", "full_kv"))
    for row in rows:
        score = row.get("main_score")
        direction = row.get("metric_direction", "higher_is_better")
        if score is not None and no_full is not None:
            if direction == "lower_is_better":
                row["personalization_gain"] = round(float(no_full) - float(score), 4)
            else:
                row["personalization_gain"] = round(float(score) - float(no_full), 4)
        else:
            row["personalization_gain"] = ""
        full_same = score_by_key.get((row["prompt_method"], "full_kv"))
        if row["kv_method"] == "full_kv":
            row["compression_drop"] = 0.0
        elif score is not None and full_same is not None:
            if direction == "lower_is_better":
                row["compression_drop"] = round(float(score) - float(full_same), 4)
            else:
                row["compression_drop"] = round(float(full_same) - float(score), 4)
        else:
            row["compression_drop"] = ""


def _debug_path(task_root: str, name: str) -> str:
    return os.path.join(ensure_dir(os.path.join(task_root, "debug_prompts")), name)


def _write_debug_rows(path: str, rows: List[dict]) -> None:
    write_jsonl(path, rows)


def _write_summary_notes(path: str, rows: List[dict], run_root: str) -> None:
    status_counts: Dict[str, int] = {}
    for row in rows:
        status = str(row.get("compression_status", ""))
        status_counts[status] = status_counts.get(status, 0) + 1
    main_metrics = sorted({f"{r.get('task')}:{r.get('main_metric')}:{r.get('metric_direction')}" for r in rows if r.get("main_metric")})
    lines = [
        "# Prompt KV Run Summary",
        "",
        f"output_dir: {run_root}",
        f"main_metrics: {', '.join(main_metrics) if main_metrics else 'unknown'}",
        "",
        "compression_status_counts:",
    ]
    for status, count in sorted(status_counts.items()):
        lines.append(f"- {status}: {count}")
    lines.extend([
        "",
        "h2o_shared note:",
        (
            "h2o_shared is a correctness-oriented H2O-style shared-index baseline. "
            "It uses attention statistics and may require output_attentions=True, so peak_memory "
            "can be higher than full_kv in sanity runs. Do not report it as a memory-saving baseline."
        ),
    ])
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _append_debug_rows(path: str, rows: List[dict]) -> None:
    old_rows = []
    if os.path.exists(path):
        from src.utils.io import read_jsonl

        old_rows = read_jsonl(path)
    write_jsonl(path, old_rows + rows)


def _policy_debug_name(method: str) -> Optional[str]:
    if method == "streamingllm_approx":
        return "streamingllm_debug.json"
    if method == "h2o_shared":
        return "h2o_debug.json"
    return None


def main(argv=None):
    args = parse_args(argv)
    cfg = read_yaml(args.config)
    run_id = args.run_id or os.environ.get("RUN_ID") or timestamp_id()
    model_cfg, data_cfg, prompt_cfg, kv_cfg, runtime_cfg = _normalized_sections(cfg, args)
    prompt_methods = _prompt_methods(cfg, args)
    prompt_specs = _prompt_specs(cfg, prompt_cfg, args)
    prompt_method_labels = [x.display_name for x in prompt_specs]
    kv_methods = [canonical_kv_method(x) for x in _kv_methods(cfg, args)]
    set_seed(int(runtime_cfg.get("seed", 42) or 42))

    run_root = _run_root(cfg, run_id)
    task = normalize_task(data_cfg.get("task", cfg.get("task", "LaMP-2")))
    task_root = ensure_dir(os.path.join(run_root, task))
    logger = Logger(os.path.join(run_root, "logs.txt"))
    logger.log(f"task={task} run_id={run_id} prompt_methods={prompt_method_labels} kv_methods={kv_methods}")

    if not os.path.exists(os.path.join(run_root, "config.yaml")):
        shutil.copyfile(args.config, os.path.join(run_root, "config.yaml"))
    effective_cfg = {
        "model": model_cfg,
        "data": data_cfg,
        "prompt": prompt_cfg,
        "kv": kv_cfg,
        "runtime": runtime_cfg,
        "prompt_methods": prompt_method_labels,
        "raw_prompt_methods": prompt_methods,
        "k_values": cfg.get("k_values") or _section(cfg, "prompt").get("k_values"),
        "kv_methods": kv_methods,
        "run_id": run_id,
    }
    _write_yaml(os.path.join(run_root, "run_config.yaml"), effective_cfg)

    samples = load_lamp_samples(data_cfg)
    logger.log(f"loaded_samples={len(samples)}")
    model = HFLMWrapper(model_cfg)

    needs_profiles = any(spec.method in {"pag", "pag_rag"} for spec in prompt_specs)
    profiles = {}
    profile_path = ""
    if needs_profiles:
        profiles, profile_path = generate_profiles(samples, task, prompt_cfg, run_root, model=model)
        logger.log(f"profile_cache_path={profile_path} profiles={len(profiles)}")
        profile_summary = write_profile_cache_summary(
            profile_path, task, os.path.join(run_root, "profile_cache_check.json"), tokenizer=model.tokenizer
        )
        logger.log(f"profile_cache_check={profile_summary}")

    task_kind = task_type(task)
    metric_name = main_metric(task_kind)
    metric_dir = metric_direction(metric_name)
    all_rows: List[dict] = []
    debug_kv_rows: List[dict] = []
    debug_written = set()
    policy_debug: Dict[str, List[dict]] = {"streamingllm_approx": [], "h2o_shared": []}
    log_interval = int(runtime_cfg.get("log_interval", 10) or 10)

    for spec in prompt_specs:
        for method in kv_methods:
            exp_name = f"{spec.display_name}__{method}"
            out_dir = ensure_dir(os.path.join(task_root, exp_name))
            logger.log(f"running {exp_name} output_dir={out_dir}")
            predictions = []
            per_sample = []
            debug_rows = []
            for i, sample in enumerate(samples, start=1):
                build = build_prompt(spec, sample, task, prompt_cfg, profiles)
                prompt = build["prompt"]
                policy = build_kv_policy(method, kv_cfg)
                pred, stats = model.generate_with_policy(prompt, policy)
                parsed = parse_prediction(pred, task) if task_kind in {"classification", "rating_regression"} else pred
                prompt_tokens = model.count_prompt_tokens(prompt)
                profile_tokens = _plain_token_count(model, build.get("profile", ""))
                history_tokens = _plain_token_count(model, build.get("history_text", ""))
                predictions.append({
                    "id": sample.get("id"),
                    "user_id": sample.get("user_id"),
                    "task": task,
                    "prompt_method": spec.display_name,
                    "prompt_method_base": spec.method,
                    "kv_method": method,
                    "prediction": pred,
                    "parsed_prediction": parsed,
                    "target": sample.get("target", ""),
                })
                debug_kv = kv_retention_row(
                    task=task,
                    sample=sample,
                    prompt_method=spec.display_name,
                    kv_method=method,
                    prompt=prompt,
                    prompt_tokens=prompt_tokens,
                    stats=stats,
                    policy=policy,
                    cfg=kv_cfg,
                )
                debug_kv_rows.append(debug_kv)
                retained_prompt = debug_kv["retained_kv_len"]
                original_prompt = debug_kv["original_kv_len"]
                per_sample.append({
                    "id": sample.get("id"),
                    "user_id": sample.get("user_id"),
                    "task": task,
                    "prompt_method": spec.display_name,
                    "kv_method": method,
                    "prompt_tokens": prompt_tokens,
                    "profile_tokens": profile_tokens,
                    "history_tokens": history_tokens,
                    "original_prompt_kv_len": original_prompt,
                    "retained_kv_len": retained_prompt,
                    "final_cache_len": stats.get("final_cache_len"),
                    "generated_tokens": stats.get("generated_tokens"),
                    "compression_ratio": (retained_prompt / original_prompt) if original_prompt else 1.0,
                    "latency": stats.get("latency"),
                    "peak_memory": stats.get("peak_memory"),
                    "tokens_per_second": stats.get("tokens_per_second"),
                    "selected_history_ids": build.get("selected_history_ids", []),
                    "retrieval_scores": build.get("retrieval_scores", []),
                    "history_source": build.get("history_source", ""),
                    "requested_k": build.get("requested_k"),
                    "actual_selected_k": build.get("actual_selected_k"),
                })
                if spec.display_name not in debug_written:
                    base_debug = {
                        "sample_id": sample.get("id"),
                        "user_id": sample.get("user_id"),
                        "prompt_method": spec.display_name,
                        "history_candidate_ids": build.get("history_candidate_ids", []),
                        "prompt": prompt,
                        "gold": sample.get("target", ""),
                        "prompt_tokens": prompt_tokens,
                        "requested_k": build.get("requested_k"),
                        "actual_selected_k": build.get("actual_selected_k"),
                        "seed": build.get("seed"),
                        "icl_strategy": build.get("icl_strategy"),
                    }
                    if spec.method == "icl":
                        base_debug.update({"selected_history_ids": build.get("selected_history_ids", [])})
                    elif spec.method == "rag":
                        base_debug.update({
                            "query": build.get("query", ""),
                            "retrieved_history_ids": build.get("retrieved_history_ids", build.get("selected_history_ids", [])),
                            "retrieval_scores": build.get("retrieval_scores", []),
                        })
                    elif spec.method in {"pag", "pag_rag"}:
                        base_debug.update({
                            "profile": build.get("profile", ""),
                            "profile_prompt": build.get("profile_prompt", ""),
                            "selected_history_ids": build.get("selected_history_ids", []),
                            "profile_tokens": profile_tokens,
                            "history_tokens": history_tokens,
                            "profile_is_cached": build.get("profile_is_cached", False),
                            "history_source": build.get("history_source", ""),
                        })
                        if spec.method == "pag_rag":
                            base_debug.update({
                                "retrieved_history_ids": build.get("retrieved_history_ids", []),
                                "retrieval_scores": build.get("retrieval_scores", []),
                            })
                    debug_rows.append(base_debug)
                if getattr(policy, "last_debug", None) and method in policy_debug:
                    row = dict(policy.last_debug)
                    row.update({
                        "sample_id": sample.get("id"),
                        "sample_index": i,
                        "prompt_method": spec.display_name,
                        "kv_method": method,
                    })
                    policy_debug[method].append(row)
                if i % log_interval == 0 or i == len(samples):
                    logger.log(f"{exp_name} progress {i}/{len(samples)}")

            preds = [r["prediction"] for r in predictions]
            golds = [r["target"] for r in predictions]
            metric_vals = _score(task, task_kind, preds, golds)
            main_score = metric_vals.get(metric_name, 0.0)
            peak_vals = [x.get("peak_memory") for x in per_sample if x.get("peak_memory") is not None]
            tps_vals = [x.get("tokens_per_second") for x in per_sample if x.get("tokens_per_second") is not None]
            row = {
                "task": task,
                "prompt_method": spec.display_name,
                "kv_method": method,
                "main_score": round(float(main_score), 4),
                "main_metric": metric_name,
                "metric_direction": metric_dir,
                "accuracy": metric_vals.get("accuracy"),
                "macro_f1": metric_vals.get("macro_f1"),
                "rouge_1": metric_vals.get("rouge_1"),
                "rouge_l": metric_vals.get("rouge_l"),
                "mae": metric_vals.get("mae"),
                "rmse": metric_vals.get("rmse"),
                "personalization_gain": "",
                "compression_drop": "",
                "avg_prompt_tokens": _avg(per_sample, "prompt_tokens"),
                "avg_profile_tokens": _avg(per_sample, "profile_tokens"),
                "avg_history_tokens": _avg(per_sample, "history_tokens"),
                "avg_original_prompt_kv_len": _avg(per_sample, "original_prompt_kv_len"),
                "avg_retained_kv_len": _avg(per_sample, "retained_kv_len"),
                "compression_ratio": _avg(per_sample, "compression_ratio"),
                "latency": _avg(per_sample, "latency"),
                "tokens_per_second": round(mean(tps_vals), 4) if tps_vals else None,
                "peak_memory": max(peak_vals) if peak_vals else None,
                "run_id": run_id,
                "output_dir": out_dir,
            }
            write_jsonl(os.path.join(out_dir, "predictions.jsonl"), predictions)
            write_jsonl(os.path.join(out_dir, "per_sample_stats.jsonl"), per_sample)
            write_json(os.path.join(out_dir, "metrics.json"), row)
            _write_yaml(os.path.join(out_dir, "run_config.yaml"), effective_cfg)
            all_rows.append(row)

            if spec.display_name not in debug_written:
                if spec.method == "icl":
                    _append_debug_rows(_debug_path(task_root, "icl_examples.jsonl"), debug_rows)
                elif spec.method == "rag":
                    _append_debug_rows(_debug_path(task_root, "rag_examples.jsonl"), debug_rows)
                elif spec.method in {"pag", "pag_rag"}:
                    _append_debug_rows(_debug_path(task_root, "pag_examples.jsonl"), debug_rows)
                debug_written.add(spec.display_name)

    _apply_relative_metrics(all_rows)
    apply_debug_summary(all_rows, debug_kv_rows, kv_cfg)
    write_jsonl(_debug_kv_path(task_root), debug_kv_rows)
    write_jsonl(os.path.join(ensure_dir(os.path.join(run_root, "debug_kv")), "debug_kv_retention.jsonl"), debug_kv_rows)
    for row in all_rows:
        write_json(os.path.join(row["output_dir"], "metrics.json"), row)
    write_csv(os.path.join(task_root, "metrics.csv"), all_rows, METRIC_FIELDS)
    write_csv(os.path.join(run_root, "metrics.csv"), all_rows, METRIC_FIELDS)
    write_csv(os.path.join(task_root, "summary.csv"), all_rows, METRIC_FIELDS)
    write_csv(os.path.join(run_root, "summary.csv"), all_rows, METRIC_FIELDS)
    _write_summary_notes(os.path.join(task_root, "summary_notes.md"), all_rows, run_root)
    _write_summary_notes(os.path.join(run_root, "summary_notes.md"), all_rows, run_root)
    for method, rows in policy_debug.items():
        name = _policy_debug_name(method)
        if name and rows:
            write_json(os.path.join(task_root, name), {"records": rows})
    write_json(os.path.join(run_root, "run_status.json"), {
        "run_id": run_id,
        "task": task,
        "num_samples": len(samples),
        "prompt_methods": prompt_method_labels,
        "kv_methods": kv_methods,
        "profile_cache_path": profile_path,
        "output_dir": run_root,
        "num_completed": len(all_rows),
    })
    logger.log(f"completed output_dir={run_root}")
    print(f"prompt_kv_output={run_root}")


if __name__ == "__main__":
    main()

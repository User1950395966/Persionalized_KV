"""Check prompt templates and metric mapping after local LaMP data audit.

This script is intended to be launched by scripts/submit_lamp_template_metric_check.sh.
It does not load an LLM or run model generation.
"""
from __future__ import annotations

import argparse
import os
from statistics import mean
from typing import Dict, List

from src.data.lamp_loader import load_lamp_samples, normalize_task, task_type
from src.evaluation.metrics import main_metric, metric_direction
from src.prompt_baselines.icl import select_icl_examples
from src.prompt_baselines.profile_generation import build_profile_prompt
from src.prompt_baselines.prompt_templates import (
    build_instruction_prompt,
    build_pag_prompt,
    detect_lamp2_label_space,
    history_id,
    render_history,
    task_instruction,
)
from src.utils.io import ensure_dir, read_json, timestamp_id, write_json, write_jsonl


DEFAULT_AUDIT_DIR = "outputs/data_audit/lamp_schema_audit"
TASKS = ["LaMP-1", "LaMP-2", "LaMP-3", "LaMP-4", "LaMP-5", "LaMP-7"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Check LaMP prompt templates and metric mapping.")
    ap.add_argument("--audit_dir", default=os.environ.get("AUDIT_DIR", DEFAULT_AUDIT_DIR))
    ap.add_argument("--data_root", default=os.environ.get("DATA_ROOT", "data"))
    ap.add_argument("--split", default="dev")
    ap.add_argument("--split_type", default="user")
    ap.add_argument("--max_samples", type=int, default=20)
    ap.add_argument("--num_examples", type=int, default=5)
    ap.add_argument("--output_root", default="outputs/data_audit")
    ap.add_argument("--run_name", default="lamp_template_metric_check")
    ap.add_argument("--run_id", default=None)
    return ap.parse_args(argv)


def recommended_metrics(task_kind: str) -> List[str]:
    if task_kind == "classification":
        return ["accuracy", "macro_f1"]
    if task_kind == "rating_regression":
        return ["mae", "rmse"]
    if task_kind in {"generation", "paraphrasing"}:
        return ["rouge_1", "rouge_l"]
    return []


def current_metrics(task_kind: str) -> List[str]:
    if task_kind == "classification":
        return ["accuracy", "macro_f1"]
    if task_kind == "rating_regression":
        return ["accuracy", "macro_f1", "mae", "rmse"]
    return ["rouge_1", "rouge_l"]


def template_name(task: str, sample: dict, cfg: dict) -> str:
    task = normalize_task(task)
    if task == "LaMP-1":
        return "lamp1_citation_identification"
    if task == "LaMP-2":
        return "lamp2_auto_category_prompt" if detect_lamp2_label_space(sample, cfg) == "news_categories" else "lamp2_auto_movie_tag_prompt"
    if task == "LaMP-3":
        return "lamp3_review_rating_prompt"
    if task == "LaMP-4":
        return "lamp4_article_headline_prompt"
    if task == "LaMP-5":
        return "lamp5_abstract_title_prompt"
    if task == "LaMP-7":
        return "lamp7_tweet_paraphrasing"
    return "generic_fallback"


def _target_leaked(task: str, instruction: str, target: str) -> bool:
    task = normalize_task(task)
    target = str(target or "").strip()
    if not target:
        return False
    low = instruction.lower()
    tlow = target.lower()
    if task == "LaMP-1" and target in {"[1]", "[2]"}:
        return False
    if task == "LaMP-2" and tlow in low:
        return False  # closed label space is intentionally listed
    if task == "LaMP-3" and target in {"1", "2", "3", "4", "5"}:
        return False  # rating scale is intentionally listed
    return tlow in low


def _history_selected(sample: dict) -> List[dict]:
    selected = select_icl_examples(sample, k=min(3, len(sample.get("profile", []) or [])), strategy="recent", seed=42)
    if selected:
        return selected
    return [{"index": i, "id": history_id(sample, item, i), "item": item} for i, item in list(enumerate(sample.get("profile", []) or []))[:3]]


def _template_matches(task: str, instruction: str, name: str, lamp2_variant: str | None) -> tuple[bool, List[str]]:
    task = normalize_task(task)
    low = instruction.lower()
    warnings: List[str] = []
    if task == "LaMP-1":
        ok = "citation-identification" in low and "candidates:" in low and "answer with only" in low
        return ok, warnings if ok else ["LaMP-1 prompt is not the citation-identification template"]
    if task == "LaMP-2":
        uses_movie = "which tag does this movie" in low or "movie description" in low
        ok = lamp2_variant != "article_or_news_category" or ("category" in low and "article" in low and not uses_movie)
        if uses_movie:
            warnings.append("LaMP-2 is using a movie-tag prompt despite local article/category audit")
        return ok, warnings
    if task == "LaMP-3":
        return "score" in low and "1 to 5" in low and "review" in low, warnings
    if task == "LaMP-4":
        return "headline" in low and "article" in low, warnings
    if task == "LaMP-5":
        return "title" in low and "abstract" in low, warnings
    if task == "LaMP-7":
        uses_next = "next tweet" in low or "write the next tweet" in low
        ok = "rewrite" in low and "original tweet" in low and "rewritten tweet" in low and not uses_next
        if uses_next:
            warnings.append("LaMP-7 still uses next-tweet generation wording")
        return ok, warnings
    return False, ["unknown task template"]


def _lamp2_variant(audit_dir: str) -> str | None:
    path = os.path.join(audit_dir, "lamp2_variant_audit.json")
    if not os.path.exists(path):
        return None
    return read_json(path).get("lamp2_variant_detection", {}).get("detected_variant")


def _row_for_task(task: str, samples: List[dict], cfg: dict, lamp2_variant: str | None) -> tuple[dict, List[dict]]:
    sample = samples[0]
    task = normalize_task(task)
    kind = task_type(task)
    metric = main_metric(kind)
    direction = metric_direction(metric)
    rec = recommended_metrics(kind)
    cur = current_metrics(kind)
    instruction = task_instruction(task, sample, cfg)
    name = template_name(task, sample, cfg)
    matches, warnings = _template_matches(task, instruction, name, lamp2_variant)
    history_rows = _history_selected(sample)
    history_text = render_history(task, sample, history_rows, cfg=cfg)
    no_profile_prompt = build_instruction_prompt(task, sample, cfg, history_text="")
    icl_prompt = build_instruction_prompt(task, sample, cfg, history_text=history_text)
    pag_prompt = build_pag_prompt(task, sample, cfg, profile="template check profile", history_text=history_text)
    profile_prompt = build_profile_prompt(task, str(sample.get("user_id", sample.get("id", ""))), sample, cfg)
    prompt_tail = pag_prompt[-1200:]
    labels_in_history = any(str(x.get("item", {}).get("output", "")).strip() for x in history_rows)
    profile_has_text = any(str(x.get("item", {}).get("input", x.get("item", {}).get("text", ""))).strip() for x in history_rows)
    if task == "LaMP-1" and not labels_in_history:
        warnings.append("Local LaMP-1 history contains historical papers, not historical citation labels; ICL/RAG should not invent labels.")
    row = {
        "task": task,
        "detected_task_type": kind,
        "main_metric": metric,
        "metric_direction": direction,
        "recommended_metrics": rec,
        "current_metrics": cur,
        "metric_mapping_pass": bool(rec) and set(rec).issubset(set(cur)) and metric in rec,
        "prompt_template_name": name,
        "uses_fallback_template": name == "generic_fallback" or instruction.strip() == f"{sample.get('query', '')}\nAnswer:",
        "template_matches_local_schema": matches,
        "gold_label_in_current_instruction": _target_leaked(task, instruction, sample.get("target", "")),
        "history_examples_include_labels": labels_in_history,
        "history_examples_include_local_profile_text": profile_has_text,
        "prompt_tail_contains_user_instruction": "### User Instruction" in pag_prompt and pag_prompt.rstrip().endswith(instruction),
        "profile_prompt_task_specific": task in profile_prompt,
        "warnings": warnings,
    }
    if task == "LaMP-2":
        row.update({
            "detected_variant": lamp2_variant,
            "uses_movie_tag_prompt": "which tag does this movie" in instruction.lower() or "movie description" in instruction.lower(),
            "uses_auto_local_label_space": detect_lamp2_label_space(sample, cfg) == "news_categories",
        })
    if task == "LaMP-7":
        row.update({
            "uses_next_tweet_generation_prompt": "next tweet" in instruction.lower(),
            "uses_paraphrasing_prompt": "rewrite" in instruction.lower() and "original tweet" in instruction.lower(),
        })
    examples = []
    for ex in samples[: int(cfg.get("num_examples", 5))]:
        ex_instruction = task_instruction(task, ex, cfg)
        ex_history_rows = _history_selected(ex)
        ex_history = render_history(task, ex, ex_history_rows, cfg=cfg)
        examples.append({
            "sample_id": ex.get("id"),
            "user_id": ex.get("user_id"),
            "task": task,
            "prompt_template_name": name,
            "target": ex.get("target", ""),
            "gold_label_in_current_instruction": _target_leaked(task, ex_instruction, ex.get("target", "")),
            "no_profile_prompt": build_instruction_prompt(task, ex, cfg, history_text=""),
            "icl_style_prompt": build_instruction_prompt(task, ex, cfg, history_text=ex_history),
            "pag_style_prompt": build_pag_prompt(task, ex, cfg, profile="template check profile", history_text=ex_history),
            "profile_generation_prompt": build_profile_prompt(task, str(ex.get("user_id", ex.get("id", ""))), ex, cfg),
            "selected_history_ids": [r["id"] for r in ex_history_rows],
        })
    return row, examples


def render_markdown(rows: List[dict], out_dir: str) -> str:
    lines = [
        "# LaMP Template and Metric Check",
        "",
        f"output_dir: {out_dir}",
        "",
        "| Task | Prompt Template | Template | Main Metric | Direction | Metric | Warnings |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['task']} | {row['prompt_template_name']} | {'PASS' if row['template_matches_local_schema'] and not row['uses_fallback_template'] else 'FAIL'} | "
            f"{row['main_metric']} | {row['metric_direction']} | {'PASS' if row['metric_mapping_pass'] else 'FAIL'} | {'; '.join(row.get('warnings', [])) or 'None'} |"
        )
    lines.extend(["", "## Verdict", ""])
    failures = [r for r in rows if not r.get("metric_mapping_pass") or not r.get("template_matches_local_schema") or r.get("uses_fallback_template") or r.get("gold_label_in_current_instruction") or not r.get("prompt_tail_contains_user_instruction")]
    lines.append("PASS" if not failures else "FAIL")
    lines.append("")
    return "\n".join(lines)


def main(argv=None):
    args = parse_args(argv)
    run_id = args.run_id or os.environ.get("RUN_ID") or timestamp_id()
    out_dir = ensure_dir(os.path.join(args.output_root, f"{args.run_name}_{run_id}"))
    examples_dir = ensure_dir(os.path.join(out_dir, "prompt_examples"))
    lamp2_variant = _lamp2_variant(args.audit_dir)
    cfg = {"lamp2_label_space": "auto", "num_examples": args.num_examples}

    print(f"project_root={os.getcwd()}")
    print(f"audit_dir={args.audit_dir}")
    print(f"data_root={args.data_root}")
    print(f"tasks={TASKS}")
    print(f"split={args.split}")
    print(f"split_type={args.split_type}")
    print(f"max_samples={args.max_samples}")
    print(f"output_dir={out_dir}")
    print(f"run_id={run_id}")

    rows = []
    for task in TASKS:
        samples = load_lamp_samples({
            "task": task,
            "split": args.split,
            "split_type": args.split_type,
            "data_root": args.data_root,
            "max_samples": args.max_samples,
        })
        row, examples = _row_for_task(task, samples, cfg, lamp2_variant)
        rows.append(row)
        write_jsonl(os.path.join(examples_dir, f"{task}_prompt_examples.jsonl"), examples)
        print(f"checked {task}: template={row['prompt_template_name']} metric={row['main_metric']} direction={row['metric_direction']}")

    failures = [r for r in rows if not r.get("metric_mapping_pass") or not r.get("template_matches_local_schema") or r.get("uses_fallback_template") or r.get("gold_label_in_current_instruction") or not r.get("prompt_tail_contains_user_instruction")]
    status = "PASS" if not failures else "FAIL"
    payload = {
        "run_id": run_id,
        "status": status,
        "audit_dir": args.audit_dir,
        "data_root": args.data_root,
        "output_dir": out_dir,
        "tasks": rows,
    }
    write_json(os.path.join(out_dir, "template_metric_check.json"), payload)
    with open(os.path.join(out_dir, "template_metric_check.md"), "w", encoding="utf-8") as f:
        f.write(render_markdown(rows, out_dir))
    print(f"template_metric_check_status={status}")
    print(f"template_metric_check_output={out_dir}")
    if status != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

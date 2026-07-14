"""Check LaMP-1 prompt history formatting without model inference.

This script is intended to be launched by scripts/submit_lamp1_history_format_safeguard.sh.
"""
from __future__ import annotations

import argparse
import os
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional

from src.data.lamp_loader import load_lamp_samples, normalize_task
from src.prompt_baselines.profile_generation import build_profile_prompt, heuristic_profile
from src.prompt_baselines.prompt_baseline_registry import build_prompt, resolve_prompt_method
from src.prompt_baselines.prompt_templates import clean_text, task_instruction
from src.utils.io import ensure_dir, read_yaml, timestamp_id, write_json, write_jsonl

FAKE_DECISION_MARKERS = [
    "User selected citation:",
    "User selected reference:",
    "Selected citation:",
    "Correct citation:",
    "Citation answer:",
    "Historical citation label:",
    "Historical citation query:",
]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="LaMP-1 history formatting safeguard.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--run_id", default=None)
    return ap.parse_args(argv)


def _candidate_labels(prompt: str) -> set[str]:
    return set(re.findall(r"^\s*(\[[^\]]+\])\s*:", prompt, flags=re.MULTILINE))


def _history_block(prompt: str) -> str:
    m = re.search(r"### User History\n(.*?)\n\n### User Instruction", prompt, flags=re.DOTALL)
    return m.group(1) if m else ""


def _status_for(row: dict) -> str:
    if row.get("gold_label_in_current_instruction"):
        return "FAIL"
    if not row.get("current_prompt_contains_candidates") and row.get("current_prompt_contains_candidates") is not None:
        return "FAIL"
    if not row.get("prompt_tail_contains_user_instruction"):
        return "FAIL"
    method = row.get("prompt_method")
    if method != "no_profile":
        if row.get("uses_fake_citation_decision_history"):
            return "FAIL"
        if not row.get("uses_author_paper_history"):
            return "FAIL"
        if not row.get("history_prompt_contains_title_or_abstract"):
            return "FAIL"
    return "PASS"


def _check_row(sample: dict, method: str, prompt: str, selected_ids: list, instruction: str) -> dict:
    history = _history_block(prompt)
    low_history = history.lower()
    low_prompt = prompt.lower()
    target = str(sample.get("target", "")).strip()
    candidate_labels = _candidate_labels(instruction)
    target_in_instruction = bool(target and target.lower() in instruction.lower())
    gold_appears_only_as_candidate = bool(target and target in candidate_labels)
    gold_leak = target_in_instruction and not gold_appears_only_as_candidate
    has_candidates = bool(candidate_labels)
    fake_markers = [m for m in FAKE_DECISION_MARKERS if m.lower() in low_history]
    has_history = method != "no_profile"
    uses_author_paper = bool(re.search(r"historical paper|title:|abstract:|paper content:", low_history)) if has_history else None
    has_title_abs = bool(re.search(r"\btitle:\b|\babstract:\b|historical paper", low_history)) if has_history else None
    warnings = []
    if method == "no_profile":
        warnings.append("no_profile intentionally has no user history block")
    if has_history and not history.strip():
        warnings.append("history block is empty")
    if fake_markers:
        warnings.append("fake citation-decision marker(s) detected in history: " + ", ".join(fake_markers))
    row = {
        "task": "LaMP-1",
        "sample_id": sample.get("id"),
        "user_id": sample.get("user_id"),
        "prompt_method": method,
        "uses_author_paper_history": uses_author_paper,
        "uses_fake_citation_decision_history": bool(fake_markers),
        "history_prompt_contains_title_or_abstract": has_title_abs,
        "history_prompt_contains_fake_user_selected_citation": bool(fake_markers),
        "current_prompt_contains_candidates": has_candidates if has_candidates else None,
        "current_prompt_contains_candidates_note": "candidate labels detected" if has_candidates else "no candidates detected in current instruction",
        "gold_label_in_current_instruction": gold_leak,
        "gold_appears_only_as_candidate": gold_appears_only_as_candidate,
        "prompt_tail_contains_user_instruction": "### User Instruction" in prompt and prompt.rstrip().endswith(instruction),
        "selected_history_ids": selected_ids,
        "warnings": warnings,
        "prompt": prompt,
        "history_block_preview": history[:1200],
    }
    row["status"] = _status_for(row)
    return row


def _profiles_for(samples: List[dict], cfg: dict) -> dict:
    profiles = {}
    for sample in samples:
        uid = str(sample.get("user_id", sample.get("id", "")))
        if uid in profiles:
            continue
        profiles[uid] = {
            "task": "LaMP-1",
            "user_id": uid,
            "profile": heuristic_profile("LaMP-1", sample, cfg),
            "profile_prompt": build_profile_prompt("LaMP-1", uid, sample, cfg),
            "num_history_items": len(sample.get("profile", []) or []),
            "profile_model": "heuristic_safeguard_only",
            "is_cached": False,
        }
    return profiles


def render_markdown(rows: List[dict], out_dir: str) -> str:
    by_method: Dict[str, List[dict]] = defaultdict(list)
    for row in rows:
        by_method[row["prompt_method"]].append(row)
    lines = [
        "# LaMP-1 History Formatting Safeguard",
        "",
        f"output_dir: {out_dir}",
        "",
        "## Summary",
        "| Prompt Method | Status | uses_author_paper_history | fake_citation_decision_detected | gold_leakage_detected | Notes |",
        "|---|---|---|---|---|---|",
    ]
    for method in ["no_profile", "icl_recent", "rag", "pag"]:
        vals = by_method.get(method, [])
        status = "PASS" if vals and all(r.get("status") == "PASS" for r in vals) else "FAIL"
        author_rate_vals = [r.get("uses_author_paper_history") is True for r in vals if r.get("uses_author_paper_history") is not None]
        author_rate = sum(author_rate_vals) / len(author_rate_vals) if author_rate_vals else None
        fake = any(r.get("uses_fake_citation_decision_history") for r in vals)
        leak = any(r.get("gold_label_in_current_instruction") for r in vals)
        notes = sorted({w for r in vals for w in r.get("warnings", [])})
        lines.append(
            f"| {method} | {status} | {author_rate if author_rate is not None else 'n/a'} | {fake} | {leak} | {'; '.join(notes) or 'None'} |"
        )
    lines.extend([
        "",
        "## Key Findings",
    ])
    if all(r.get("status") == "PASS" for r in rows):
        lines.append("- PASS: LaMP-1 history prompts use author historical paper content and do not fabricate citation-decision labels.")
    else:
        lines.append("- FAIL: one or more LaMP-1 prompts violate the history formatting safeguard.")
    lines.extend([
        "- Current candidate labels may include the gold label as part of the task input; this is recorded as `gold_appears_only_as_candidate` and is not treated as leakage.",
        "",
        "## Prompt Examples",
    ])
    for method in ["no_profile", "icl_recent", "rag", "pag"]:
        vals = by_method.get(method, [])[:2]
        lines.append(f"### {method}")
        for row in vals:
            lines.append(f"- sample={row.get('sample_id')} status={row.get('status')} selected={row.get('selected_history_ids')} warnings={row.get('warnings')}")
    lines.extend([
        "",
        "## Recommendation",
        "Proceed to PROPER-style full_kv sanity only if all prompt methods are PASS.",
    ])
    return "\n".join(lines) + "\n"


def main(argv=None):
    args = parse_args(argv)
    cfg = read_yaml(args.config)
    run_id = args.run_id or os.environ.get("RUN_ID") or timestamp_id()
    task = normalize_task(cfg.get("task", "LaMP-1"))
    if task != "LaMP-1":
        raise ValueError("lamp1_history_format_safeguard only supports LaMP-1")
    out_dir = ensure_dir(os.path.join(cfg.get("output_root", "outputs/data_audit"), f"{cfg.get('run_name', 'lamp1_history_format_safeguard')}_{run_id}"))
    examples_dir = ensure_dir(os.path.join(out_dir, "prompt_examples"))
    print(f"project_root={os.getcwd()}")
    print(f"config={args.config}")
    print(f"task={task}")
    print(f"split={cfg.get('split', 'dev')}")
    print(f"split_type={cfg.get('split_type', 'user')}")
    print(f"max_samples={cfg.get('max_samples', 50)}")
    print(f"output_dir={out_dir}")
    print(f"run_id={run_id}")

    samples = load_lamp_samples({
        "task": task,
        "split": cfg.get("split", "dev"),
        "split_type": cfg.get("split_type", "user"),
        "data_root": cfg.get("data_root", os.environ.get("DATA_ROOT", "data")),
        "max_samples": int(cfg.get("max_samples", 50) or 50),
    })
    profiles = _profiles_for(samples, cfg)
    all_rows = []
    methods = list(cfg.get("prompt_methods") or ["no_profile", "icl_recent", "rag", "pag"])
    for method in methods:
        spec = resolve_prompt_method(method, cfg)
        method_rows = []
        for sample in samples:
            build = build_prompt(spec, sample, task, cfg, profiles)
            prompt = build["prompt"]
            instruction = task_instruction(task, sample, cfg)
            selected = build.get("selected_history_ids") or build.get("retrieved_history_ids") or []
            row = _check_row(sample, spec.display_name, prompt, selected, instruction)
            method_rows.append(row)
        write_jsonl(os.path.join(examples_dir, f"{spec.display_name}_examples.jsonl"), method_rows)
        all_rows.extend(method_rows)
        status = "PASS" if all(r["status"] == "PASS" for r in method_rows) else "FAIL"
        print(f"checked {spec.display_name}: {status} rows={len(method_rows)}")

    by_method = defaultdict(list)
    for row in all_rows:
        by_method[row["prompt_method"]].append({k: v for k, v in row.items() if k != "prompt"})
    method_status = {m: ("PASS" if rows and all(r.get("status") == "PASS" for r in rows) else "FAIL") for m, rows in by_method.items()}
    status = "PASS" if method_status and all(x == "PASS" for x in method_status.values()) else "FAIL"
    payload = {
        "run_id": run_id,
        "status": status,
        "config_path": args.config,
        "output_dir": out_dir,
        "task": task,
        "method_status": method_status,
        "summary_counts": dict(Counter(r["status"] for r in all_rows)),
        "rows": [{k: v for k, v in r.items() if k != "prompt"} for r in all_rows],
    }
    write_json(os.path.join(out_dir, "lamp1_history_format_safeguard.json"), payload)
    with open(os.path.join(out_dir, "lamp1_history_format_safeguard.md"), "w", encoding="utf-8") as f:
        f.write(render_markdown(all_rows, out_dir))
    print(f"lamp1_history_format_safeguard_status={status}")
    print(f"lamp1_history_format_safeguard_output={out_dir}")
    if status != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

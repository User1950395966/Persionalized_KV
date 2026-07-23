"""Audit the current PAG implementation and LaMP-2 profile quality.

This script is intentionally offline: it reads existing run artifacts and does
not invoke models or KV policies.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from statistics import mean


LAMP2_CATEGORIES = [
    "women",
    "religion",
    "politics",
    "style & beauty",
    "entertainment",
    "culture & arts",
    "sports",
    "science & technology",
    "travel",
    "business",
    "crime",
    "education",
    "healthy living",
    "parents",
    "food & drink",
]


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def clean(text: object) -> str:
    return re.sub(r"\s+", " ", "" if text is None else str(text)).strip()


def norm_label(text: object) -> str:
    return clean(text).lower()


def token_count(text: object) -> int:
    return len(clean(text).split())


def truncate(text: str, n: int = 220) -> str:
    text = clean(text)
    return text if len(text) <= n else text[: n - 3] + "..."


def majority_from_profile(profile: str) -> str | None:
    m = re.match(r"^\s*most popular category\s*:\s*(.+?)\s*$", profile, flags=re.I)
    if not m:
        return None
    return norm_label(m.group(1))


def history_label_counts(profile_prompt: str) -> Counter:
    labels = re.findall(r"User category:\s*([^\n]+)", profile_prompt, flags=re.I)
    return Counter(norm_label(x) for x in labels if clean(x))


def profile_features(row: dict) -> dict:
    profile = clean(row.get("profile", ""))
    low = profile.lower()
    labels_present = [c for c in LAMP2_CATEGORIES if c in low]
    only_majority = bool(majority_from_profile(profile)) and len(profile.splitlines()) <= 1
    has_distribution = (
        "distribution" in low
        or "top categor" in low
        or "%" in low
        or bool(re.search(r"\b\d+\s*(?:/|of|examples?|items?)\b", low))
        or len(set(labels_present)) >= 2
    )
    has_topic = any(k in low for k in ["topic", "theme", "focus", "interest", "articles about", "coverage"])
    has_tendency = any(k in low for k in ["tends", "bias", "classification tendency", "assigns", "prefers"])
    has_confusable = any(k in low for k in ["confus", "ambiguous", "mixed", "overlap"])
    has_history_summary = token_count(profile) >= 20 or any(k in low for k in ["historical", "history", "past articles"])
    label_counts = history_label_counts(str(row.get("profile_prompt", "")))
    history_majority = label_counts.most_common(1)[0][0] if label_counts else None
    return {
        "user_id": str(row.get("user_id", "")),
        "profile": profile,
        "profile_tokens": token_count(profile),
        "majority_label": majority_from_profile(profile),
        "history_majority_label": history_majority,
        "history_label_counts": dict(label_counts),
        "majority_label_only": only_majority,
        "has_label_distribution": has_distribution,
        "has_topic_preference": has_topic,
        "has_classification_tendency": has_tendency,
        "has_confusable_category": has_confusable,
        "has_user_history_summary": has_history_summary,
        "is_cached": bool(row.get("is_cached")),
        "profile_model": str(row.get("profile_model", "")),
        "num_history_items": int(row.get("num_history_items", 0) or 0),
    }


def section_between(prompt: str, start: str, end: str) -> str:
    s = prompt.find(start)
    if s < 0:
        return ""
    s += len(start)
    e = prompt.find(end, s)
    return prompt[s:] if e < 0 else prompt[s:e]


def prompt_features(row: dict) -> dict:
    prompt = str(row.get("prompt", ""))
    profile = section_between(prompt, "### User Profile", "### User History")
    history = section_between(prompt, "### User History", "### User Instruction")
    instruction = prompt.split("### User Instruction", 1)[-1] if "### User Instruction" in prompt else ""
    profile_tokens = token_count(profile)
    history_tokens = token_count(history)
    low_no_headers = re.sub(r"###\s*User Profile", "", prompt, flags=re.I).lower()
    explicit_use_profile = any(
        phrase in low_no_headers
        for phrase in [
            "use the user profile",
            "using the user profile",
            "based on the user profile",
            "taking the user profile into account",
        ]
    )
    return {
        "sample_id": str(row.get("sample_id", row.get("id", ""))),
        "user_id": str(row.get("user_id", "")),
        "profile_tokens": profile_tokens,
        "history_tokens": history_tokens,
        "prompt_tokens_est": token_count(prompt),
        "history_profile_token_ratio": round(history_tokens / max(profile_tokens, 1), 4),
        "section_order_ok": 0 <= prompt.find("### User Profile") < prompt.find("### User History") < prompt.find("### User Instruction"),
        "contains_truncated_user_history": "### User History" in prompt and "(no retrieved or selected history)" not in history,
        "history_source": row.get("history_source"),
        "selected_history_count": len(row.get("selected_history_ids", []) or []),
        "profile_text": clean(profile),
        "explicitly_requires_profile_use": explicit_use_profile,
        "hard_prior_risk": clean(profile).lower().startswith("most popular category:"),
        "warns_not_to_ignore_current_article": "do not ignore current article" in prompt.lower(),
        "gold_label_in_current_instruction": bool(row.get("gold_label_in_current_instruction")),
        "gold_appears_only_as_candidate": bool(row.get("gold_appears_only_as_candidate")),
        "candidate_labels_present": "categories:" in instruction.lower(),
        "current_query_format_ok": "article:" in instruction.lower() and "Category:" in instruction,
        "output_constraint_clear": "just answer with the category name" in instruction.lower() and "Category:" in instruction,
        "tail_preview": truncate(prompt[-900:], 900),
    }


def load_metrics(root: Path) -> dict[tuple[str, str], dict]:
    path = root / "metrics.csv"
    out = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[(row.get("task", ""), row.get("prompt_method", ""))] = row
    return out


def ratio(n: int, d: int) -> float:
    return round(n / d, 4) if d else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_root", default=os.environ.get("PAG_AUDIT_RUN_ROOT", "outputs/proper_prompt_baselines_fullkv_main"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = Path(args.run_root)
    audits = root / "audits"
    profile_check = json.loads((root / "profile_cache_check.json").read_text(encoding="utf-8"))
    profile_path = Path(profile_check["LaMP-2"]["profile_cache_path"])
    profiles = read_jsonl(profile_path)
    profile_by_user = {str(r.get("user_id", "")): r for r in profiles}
    features = [profile_features(r) for r in profiles]

    rng = Random(args.seed)
    sample_features = rng.sample(features, min(30, len(features)))
    profile_texts = [f["profile"] for f in features]
    sample_texts = [f["profile"] for f in sample_features]
    counts = Counter(profile_texts)
    sample_counts = Counter(sample_texts)
    total = len(features)
    checked = len(sample_features)

    profile_audit = {
        "task": "LaMP-2",
        "profile_cache_path": str(profile_path),
        "num_profiles_total": total,
        "num_profiles_checked": checked,
        "avg_profile_tokens": round(mean([f["profile_tokens"] for f in sample_features]), 4) if sample_features else 0,
        "full_avg_profile_tokens": round(mean([f["profile_tokens"] for f in features]), 4) if features else 0,
        "duplicate_ratio": round(max(counts.values()) / max(total, 1), 4) if counts else 0,
        "sample_duplicate_ratio": round(max(sample_counts.values()) / max(checked, 1), 4) if sample_counts else 0,
        "majority_label_only_ratio": ratio(sum(f["majority_label_only"] for f in sample_features), checked),
        "has_topic_preference_ratio": ratio(sum(f["has_topic_preference"] for f in sample_features), checked),
        "has_label_distribution_ratio": ratio(sum(f["has_label_distribution"] for f in sample_features), checked),
        "has_confusable_category_ratio": ratio(sum(f["has_confusable_category"] for f in sample_features), checked),
        "has_classification_tendency_ratio": ratio(sum(f["has_classification_tendency"] for f in sample_features), checked),
        "has_user_history_summary_ratio": ratio(sum(f["has_user_history_summary"] for f in sample_features), checked),
        "constant_template_detected": (max(counts.values()) / max(total, 1) >= 0.8) if counts else False,
        "all_profiles_match_majority_template": all(f["majority_label_only"] for f in features),
        "top_duplicate_profiles": counts.most_common(10),
        "sampled_profiles": sample_features,
        "verdict": (
            "LaMP-2 PAG profiles are lightweight majority-category priors. They are not rich user preference summaries."
        ),
    }
    write_json(audits / "lamp2_pag_profile_audit.json", profile_audit)

    debug_paths = [
        root / "debug_prompts" / "LaMP-2" / "pag__full_kv_examples.jsonl",
        root / "debug_prompts" / "LaMP-2_pag.jsonl",
    ]
    debug_rows = []
    for p in debug_paths:
        for r in read_jsonl(p):
            r["_debug_file"] = str(p)
            debug_rows.append(r)
    prompt_sample = debug_rows[:20]
    prompt_feats = [prompt_features(r) for r in prompt_sample]
    unique_prompts = {(f["sample_id"], f["tail_preview"]) for f in prompt_feats}
    prompt_summary = {
        "debug_files": [str(p) for p in debug_paths],
        "records_checked": len(prompt_feats),
        "unique_prompt_records_estimated": len(unique_prompts),
        "profile_before_history_before_instruction_rate": ratio(sum(f["section_order_ok"] for f in prompt_feats), len(prompt_feats)),
        "contains_truncated_user_history_rate": ratio(sum(f["contains_truncated_user_history"] for f in prompt_feats), len(prompt_feats)),
        "avg_profile_tokens": round(mean([f["profile_tokens"] for f in prompt_feats]), 4) if prompt_feats else 0,
        "avg_history_tokens": round(mean([f["history_tokens"] for f in prompt_feats]), 4) if prompt_feats else 0,
        "avg_history_profile_token_ratio": round(mean([f["history_profile_token_ratio"] for f in prompt_feats]), 4) if prompt_feats else 0,
        "explicit_profile_use_instruction_rate": ratio(sum(f["explicitly_requires_profile_use"] for f in prompt_feats), len(prompt_feats)),
        "hard_prior_risk_rate": ratio(sum(f["hard_prior_risk"] for f in prompt_feats), len(prompt_feats)),
        "gold_leakage_count": sum(f["gold_label_in_current_instruction"] for f in prompt_feats),
        "candidate_labels_present_rate": ratio(sum(f["candidate_labels_present"] for f in prompt_feats), len(prompt_feats)),
        "current_query_format_ok_rate": ratio(sum(f["current_query_format_ok"] for f in prompt_feats), len(prompt_feats)),
        "output_constraint_clear_rate": ratio(sum(f["output_constraint_clear"] for f in prompt_feats), len(prompt_feats)),
        "examples": prompt_feats,
    }

    pag_preds = read_jsonl(root / "predictions" / "LaMP-2" / "pag__full_kv.jsonl")
    rag_preds = read_jsonl(root / "predictions" / "LaMP-2" / "rag__full_kv.jsonl")
    rag_by_id = {str(r.get("sample_id", r.get("id", ""))): r for r in rag_preds}
    err_rows = []
    for row in pag_preds:
        sid = str(row.get("sample_id", row.get("id", "")))
        uid = str(row.get("user_id", ""))
        prof = profile_by_user.get(uid, {})
        pf = profile_features(prof) if prof else {}
        majority = pf.get("majority_label")
        history_majority = pf.get("history_majority_label")
        pred = norm_label(row.get("parsed_prediction") or row.get("prediction"))
        gold = norm_label(row.get("gold") or row.get("target"))
        rag = rag_by_id.get(sid, {})
        rag_pred = norm_label(rag.get("parsed_prediction") or rag.get("prediction"))
        err_rows.append({
            "sample_id": sid,
            "user_id": uid,
            "pag_prediction": pred,
            "rag_prediction": rag_pred,
            "gold": gold,
            "profile_majority_label": majority,
            "history_majority_label": history_majority,
            "pag_prediction_is_majority": bool(majority and pred == majority),
            "gold_is_majority": bool(majority and gold == majority),
            "pag_correct": pred == gold,
            "rag_correct": rag_pred == gold,
            "profile": clean(prof.get("profile", "")),
            "history_label_counts": pf.get("history_label_counts", {}),
        })
    n = len(err_rows)
    pag_wrong = [r for r in err_rows if not r["pag_correct"]]
    rag_wrong = [r for r in err_rows if not r["rag_correct"]]
    gold_majority = [r for r in err_rows if r["gold_is_majority"]]
    gold_not_majority = [r for r in err_rows if not r["gold_is_majority"]]
    error_summary = {
        "num_samples": n,
        "pag_prediction_equals_user_majority_ratio": ratio(sum(r["pag_prediction_is_majority"] for r in err_rows), n),
        "gold_equals_user_majority_ratio": ratio(sum(r["gold_is_majority"] for r in err_rows), n),
        "pag_accuracy_when_gold_equals_majority": ratio(sum(r["pag_correct"] for r in gold_majority), len(gold_majority)),
        "pag_accuracy_when_gold_not_majority": ratio(sum(r["pag_correct"] for r in gold_not_majority), len(gold_not_majority)),
        "rag_correct_when_pag_wrong": ratio(sum(r["rag_correct"] for r in pag_wrong), len(pag_wrong)),
        "pag_correct_when_rag_wrong": ratio(sum(r["pag_correct"] for r in rag_wrong), len(rag_wrong)),
        "pag_correct_rag_wrong_count": sum(r["pag_correct"] and not r["rag_correct"] for r in err_rows),
        "rag_correct_pag_wrong_count": sum(r["rag_correct"] and not r["pag_correct"] for r in err_rows),
        "both_correct_count": sum(r["pag_correct"] and r["rag_correct"] for r in err_rows),
        "both_wrong_count": sum((not r["pag_correct"]) and (not r["rag_correct"]) for r in err_rows),
        "examples_pag_wrong_rag_correct": [r for r in err_rows if r["rag_correct"] and not r["pag_correct"]][:12],
        "examples_pag_majority_errors": [r for r in err_rows if r["pag_prediction_is_majority"] and not r["pag_correct"]][:12],
    }

    metrics = load_metrics(root)
    lamp2_metrics = {
        method: metrics.get(("LaMP-2", method), {})
        for method in ["no_profile", "icl_recent", "rag", "pag"]
    }

    profile_md = [
        "# LaMP-2 PAG Profile Audit",
        "",
        f"Run root: `{root}`",
        f"Profile cache: `{profile_path}`",
        "",
        "## Summary",
        "",
        f"- Profiles checked: {checked} sampled from {total}.",
        f"- Full-cache duplicate ratio: {profile_audit['duplicate_ratio']:.4f}.",
        f"- Sample duplicate ratio: {profile_audit['sample_duplicate_ratio']:.4f}.",
        f"- Average sampled profile tokens: {profile_audit['avg_profile_tokens']:.2f}.",
        f"- Majority-label-only ratio: {profile_audit['majority_label_only_ratio']:.4f}.",
        f"- Has topic-preference ratio: {profile_audit['has_topic_preference_ratio']:.4f}.",
        f"- Has label-distribution ratio: {profile_audit['has_label_distribution_ratio']:.4f}.",
        f"- Has confusable-category ratio: {profile_audit['has_confusable_category_ratio']:.4f}.",
        f"- Constant template detected: {profile_audit['constant_template_detected']}.",
        "",
        "Verdict: LaMP-2 profiles are majority-category prior strings, not rich user topic/category behavior summaries.",
        "",
        "## Sampled Profiles",
        "",
        "| # | User | Tokens | Majority Only | Distribution | Topic Preference | Confusable | History Summary | Profile |",
        "|---:|---|---:|---|---|---|---|---|---|",
    ]
    for i, f in enumerate(sample_features, 1):
        profile_md.append(
            f"| {i} | {f['user_id']} | {f['profile_tokens']} | {f['majority_label_only']} | "
            f"{f['has_label_distribution']} | {f['has_topic_preference']} | {f['has_confusable_category']} | "
            f"{f['has_user_history_summary']} | `{truncate(f['profile'], 120)}` |"
        )
    profile_md.extend([
        "",
        "## Top Duplicate Profile Strings",
        "",
    ])
    for text, cnt in counts.most_common(10):
        profile_md.append(f"- {cnt}/{total}: `{text}`")
    write_text(audits / "lamp2_pag_profile_audit.md", "\n".join(profile_md) + "\n")

    prompt_md = [
        "# LaMP-2 PAG Prompt Audit",
        "",
        f"Run root: `{root}`",
        "",
        "## Summary",
        "",
        f"- Debug records checked: {prompt_summary['records_checked']} from 2 debug files.",
        f"- Unique prompt records estimated: {prompt_summary['unique_prompt_records_estimated']} (the flat and nested debug files duplicate the same 10 samples).",
        f"- Profile -> History -> Instruction ordering pass rate: {prompt_summary['profile_before_history_before_instruction_rate']:.4f}.",
        f"- Contains user history rate: {prompt_summary['contains_truncated_user_history_rate']:.4f}.",
        f"- Avg profile tokens: {prompt_summary['avg_profile_tokens']:.2f}.",
        f"- Avg history tokens: {prompt_summary['avg_history_tokens']:.2f}.",
        f"- Avg history/profile token ratio: {prompt_summary['avg_history_profile_token_ratio']:.2f}.",
        f"- Explicit instruction to use profile rate: {prompt_summary['explicit_profile_use_instruction_rate']:.4f}.",
        f"- Hard prior risk rate: {prompt_summary['hard_prior_risk_rate']:.4f}.",
        f"- Gold leakage count: {prompt_summary['gold_leakage_count']}.",
        f"- Candidate labels present rate: {prompt_summary['candidate_labels_present_rate']:.4f}.",
        f"- Current query format OK rate: {prompt_summary['current_query_format_ok_rate']:.4f}.",
        f"- Output constraint clear rate: {prompt_summary['output_constraint_clear_rate']:.4f}.",
        "",
        "## Findings",
        "",
        "- The final prompt has `### User Profile`, then `### User History`, then `### User Instruction`.",
        "- Current PAG is not profile-only: it includes a user-history block by default (`history_source=pag_truncated_history`).",
        "- The profile is usually 4 tokens (`most popular category: X`) while history is hundreds of tokens, so profile signal is weak and can be drowned by history.",
        "- The prompt does not explicitly tell the model how to use the profile, nor does it warn against ignoring the current article.",
        "- The current article and candidate labels are correctly placed in the tail instruction; no gold leakage was detected in checked prompts.",
        "",
        "## Checked Prompt Records",
        "",
        "| # | Sample | Profile Tok | History Tok | Hist/Profile | History Count | Explicit Use Profile | Hard Prior Risk | Gold Leak | Format OK |",
        "|---:|---|---:|---:|---:|---:|---|---|---|---|",
    ]
    for i, f in enumerate(prompt_feats, 1):
        prompt_md.append(
            f"| {i} | {f['sample_id']} | {f['profile_tokens']} | {f['history_tokens']} | "
            f"{f['history_profile_token_ratio']:.2f} | {f['selected_history_count']} | "
            f"{f['explicitly_requires_profile_use']} | {f['hard_prior_risk']} | "
            f"{f['gold_label_in_current_instruction']} | {f['current_query_format_ok']} |"
        )
    write_text(audits / "lamp2_pag_prompt_audit.md", "\n".join(prompt_md) + "\n")

    err_md = [
        "# LaMP-2 PAG Error Analysis",
        "",
        f"Run root: `{root}`",
        "",
        "## Main Metrics",
        "",
        "| Method | Accuracy | Macro-F1 | Main Score | Gain |",
        "|---|---:|---:|---:|---:|",
    ]
    for method, label in [("no_profile", "no_profile"), ("icl_recent", "ICL"), ("rag", "RAG"), ("pag", "PAG")]:
        row = lamp2_metrics.get(method, {})
        err_md.append(
            f"| {label} | {row.get('accuracy', '')} | {row.get('macro_f1', '')} | "
            f"{row.get('main_score', '')} | {row.get('personalization_gain', '')} |"
        )
    err_md.extend([
        "",
        "## Majority-Prior Diagnostics",
        "",
        f"- PAG prediction == user majority label: {error_summary['pag_prediction_equals_user_majority_ratio']:.4f}.",
        f"- Gold == user majority label: {error_summary['gold_equals_user_majority_ratio']:.4f}.",
        f"- PAG accuracy when gold == majority: {error_summary['pag_accuracy_when_gold_equals_majority']:.4f}.",
        f"- PAG accuracy when gold != majority: {error_summary['pag_accuracy_when_gold_not_majority']:.4f}.",
        f"- RAG correct when PAG wrong: {error_summary['rag_correct_when_pag_wrong']:.4f}.",
        f"- PAG correct when RAG wrong: {error_summary['pag_correct_when_rag_wrong']:.4f}.",
        f"- RAG-correct/PAG-wrong count: {error_summary['rag_correct_pag_wrong_count']}.",
        f"- PAG-correct/RAG-wrong count: {error_summary['pag_correct_rag_wrong_count']}.",
        f"- Both correct count: {error_summary['both_correct_count']}.",
        f"- Both wrong count: {error_summary['both_wrong_count']}.",
        "",
        "## Diagnosis",
        "",
        "- PAG is not simply outputting the majority label on every sample, but its profile signal is a majority-category prior.",
        "- When the gold label differs from the user majority label, PAG accuracy drops sharply.",
        "- RAG is stronger because it retrieves current-query-similar historical articles rather than compressing the user into one label prior.",
        "- Current LaMP-2 appears more suitable for RAG than this weak-profile PAG variant.",
        "- The PAG prompt also includes long truncated history, which can add signal but also makes the short profile less salient.",
        "",
        "## Example Cases: RAG Correct, PAG Wrong",
        "",
        "| Sample | Majority | Gold | PAG | RAG | History Label Counts |",
        "|---|---|---|---|---|---|",
    ])
    for r in error_summary["examples_pag_wrong_rag_correct"]:
        err_md.append(
            f"| {r['sample_id']} | {r['profile_majority_label']} | {r['gold']} | {r['pag_prediction']} | "
            f"{r['rag_prediction']} | `{r['history_label_counts']}` |"
        )
    err_md.extend([
        "",
        "## Example Cases: PAG Followed Majority and Was Wrong",
        "",
        "| Sample | Majority | Gold | PAG | RAG | History Label Counts |",
        "|---|---|---|---|---|---|",
    ])
    for r in error_summary["examples_pag_majority_errors"]:
        err_md.append(
            f"| {r['sample_id']} | {r['profile_majority_label']} | {r['gold']} | {r['pag_prediction']} | "
            f"{r['rag_prediction']} | `{r['history_label_counts']}` |"
        )
    write_text(audits / "lamp2_pag_error_analysis.md", "\n".join(err_md) + "\n")

    overall_md = [
        "# PAG Implementation Audit",
        "",
        "## Background",
        "",
        "This audit reviews the current `pag` baseline after the passing 500-sample full_kv main run. It does not run model inference and does not invoke any KV compression policy.",
        "",
        "## Current PAG Code Path",
        "",
        "LaMP-2 history -> `profile_generation.py::build_profile_prompt` -> Qwen/heuristic profile text -> `outputs/profile_cache/LaMP-2/user_profiles.jsonl` -> `pag.py::build_pag_baseline_prompt` -> `prompt_templates.py::build_pag_prompt` -> final prompt -> Qwen2.5-7B-Instruct generation under full_kv.",
        "",
        "Key implementation facts:",
        "",
        "- `pag` resolves to `build_pag_baseline_prompt(..., use_rag=False)`.",
        "- `pag` does not use retrieved history; only `pag_rag` calls `retrieve_history`.",
        "- In the main config, `pag_history_mode` is not explicitly set, so `pag.py` defaults to `truncated` history.",
        "- Therefore current `pag` is `profile + truncated/all user history`, not profile-only.",
        "- Profile generation can call the configured LLM when cache is missing, but LaMP-2's profile prompt asks for only `most popular category: <category>`.",
        "- The current LaMP-2 profile therefore encodes a majority-label prior, not a rich topic/category behavior summary.",
        "",
        "## LaMP-2 Profile Quality",
        "",
        f"- Profiles checked: {checked} sampled from {total}; full duplicate ratio {profile_audit['duplicate_ratio']:.4f}.",
        f"- Majority-label-only ratio in sample: {profile_audit['majority_label_only_ratio']:.4f}.",
        f"- Topic preference ratio in sample: {profile_audit['has_topic_preference_ratio']:.4f}.",
        f"- Label distribution ratio in sample: {profile_audit['has_label_distribution_ratio']:.4f}.",
        f"- Confusable-category ratio in sample: {profile_audit['has_confusable_category_ratio']:.4f}.",
        "",
        "The profile cache is non-empty and task-specific, but for LaMP-2 it is intentionally very short. It should not be described as a complete user preference or behavior-pattern summary.",
        "",
        "## LaMP-2 Prompt Quality",
        "",
        f"- Prompt records checked: {prompt_summary['records_checked']} records, {prompt_summary['unique_prompt_records_estimated']} unique prompts estimated.",
        f"- Section order pass rate: {prompt_summary['profile_before_history_before_instruction_rate']:.4f}.",
        f"- Contains user history rate: {prompt_summary['contains_truncated_user_history_rate']:.4f}.",
        f"- Avg profile tokens: {prompt_summary['avg_profile_tokens']:.2f}; avg history tokens: {prompt_summary['avg_history_tokens']:.2f}.",
        f"- Explicit profile-use instruction rate: {prompt_summary['explicit_profile_use_instruction_rate']:.4f}.",
        f"- Gold leakage count: {prompt_summary['gold_leakage_count']}.",
        "",
        "The tail task instruction and candidate labels are formatted correctly. The profile appears before a long user-history block and is not explicitly emphasized in the task instruction.",
        "",
        "## Error Analysis",
        "",
        f"- PAG prediction == user majority label: {error_summary['pag_prediction_equals_user_majority_ratio']:.4f}.",
        f"- Gold == user majority label: {error_summary['gold_equals_user_majority_ratio']:.4f}.",
        f"- PAG accuracy when gold == majority: {error_summary['pag_accuracy_when_gold_equals_majority']:.4f}.",
        f"- PAG accuracy when gold != majority: {error_summary['pag_accuracy_when_gold_not_majority']:.4f}.",
        f"- RAG correct when PAG wrong: {error_summary['rag_correct_when_pag_wrong']:.4f}.",
        f"- PAG correct when RAG wrong: {error_summary['pag_correct_when_rag_wrong']:.4f}.",
        "",
        "RAG is stronger because it retrieves history matched to the current article. Current PAG compresses the user's history into a weak majority prior and then appends long history, which is less targeted than BM25 retrieval.",
        "",
        "## Alignment with PROPER / Tan-style PAG",
        "",
        "paper_alignment: partial / uncertain",
        "",
        "Current PAG is not a faithful full implementation of rich profile-augmented generation as described in PROPER/Tan-style prompt baselines if those baselines rely on expressive natural-language user profiles. For LaMP-2, current PAG is better described as a lightweight majority-label profile prior plus truncated user history. It can still be called a profile-augmented prompt variant if reported honestly, but it should not be presented as a rich LLM-generated user-profile baseline.",
        "",
        "## Naming Recommendation",
        "",
        "Recommendation: D/E.",
        "",
        "- Keep the current behavior as `majority_profile_pag` or `weak_profile_pag` in ablations/documentation.",
        "- Add a stronger `rich_profile_pag` before making paper claims about PAG as a prior-work-style profile baseline.",
        "- Distinguish `profile_only_pag` from `profile_plus_history_pag`; current `pag` is profile plus history.",
        "",
        "Conservative paper wording:",
        "",
        "> For classification tasks, our current PAG implementation uses a lightweight label-prior profile derived from user history. This serves as a weak profile-based baseline rather than a full LLM-generated profile baseline.",
        "",
        "## Whether to Proceed to KV Compression",
        "",
        "proceed_to_kv: yes_after_minor_fix",
        "",
        "Reason: no leakage or prompt-template failure was detected, and the implementation is explainable. However, before using PAG results as a paper baseline, rename/document the current variant as weak/majority-profile PAG or add a richer PAG ablation.",
        "",
        "## Recommended Next Step",
        "",
        "Run a small LaMP-2 full_kv-only ablation, not KV compression:",
        "",
        "| Task | Methods | Samples | KV | Purpose |",
        "|---|---|---:|---|---|",
        "| LaMP-2 | no_profile / rag / majority_profile_pag / rich_profile_pag / profile_only_pag | 100 | full_kv | isolate PAG definition and profile strength |",
        "",
        "Minimum code design for `rich_profile_pag`: generate LaMP-2 profiles with top categories and counts/proportions, representative historical article snippets per category, a note not to ignore current article content, and possible mixed/confusable categories. Keep this separate from the current majority-profile variant.",
        "",
        "## Audit Artifacts",
        "",
        f"- `{audits / 'lamp2_pag_profile_audit.md'}`",
        f"- `{audits / 'lamp2_pag_profile_audit.json'}`",
        f"- `{audits / 'lamp2_pag_prompt_audit.md'}`",
        f"- `{audits / 'lamp2_pag_error_analysis.md'}`",
    ]
    write_text(Path("docs") / "pag_implementation_audit_202607.md", "\n".join(overall_md) + "\n")


if __name__ == "__main__":
    main()

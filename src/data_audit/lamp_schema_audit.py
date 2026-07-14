"""Schema audit for local LaMP data.

The audit keeps two views of each task:
- raw LaMP question/output files for field-level schema inspection;
- the project's normalized ``load_lamp_samples`` output for prompt baseline compatibility.
"""
from __future__ import annotations

import os
import re
from collections import Counter
from statistics import mean
from typing import Dict, Iterable, List, Optional, Tuple

from src.data.lamp_loader import _lamp_dir_paths, load_lamp_samples, normalize_task
from src.utils.io import read_json

INPUT_CANDIDATES = ["input", "query", "question", "abstract", "article", "review", "tweet", "text"]
OUTPUT_CANDIDATES = ["output", "target", "label", "category", "score", "title", "answer"]
HISTORY_CANDIDATES = ["profile", "history", "user_history", "user_profile"]
SHORT_TEXT_LIMIT = 220


def clean_text(value) -> str:
    return re.sub(r"\s+", " ", "" if value is None else str(value)).strip()


def truncate(value, limit: int = SHORT_TEXT_LIMIT) -> str:
    text = clean_text(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def token_estimate(text: str) -> int:
    return len(clean_text(text).split())


def _stats(vals: Iterable[int | float]) -> dict:
    vals = list(vals)
    if not vals:
        return {"avg": 0, "min": 0, "max": 0}
    return {"avg": round(mean(vals), 4), "min": min(vals), "max": max(vals)}


def _len_stats(vals: Iterable[str]) -> dict:
    lengths = [len(clean_text(x)) for x in vals if clean_text(x)]
    toks = [token_estimate(x) for x in vals if clean_text(x)]
    return {
        "avg_chars": round(mean(lengths), 4) if lengths else 0,
        "min_chars": min(lengths) if lengths else 0,
        "max_chars": max(lengths) if lengths else 0,
        "avg_tokens_estimated": round(mean(toks), 4) if toks else 0,
        "min_tokens_estimated": min(toks) if toks else 0,
        "max_tokens_estimated": max(toks) if toks else 0,
    }


def _load_raw_task(data_root: str, task: str, split: str, split_type: str) -> tuple[list[dict], dict[str, str], dict]:
    q_path, o_path = _lamp_dir_paths(data_root, task, split, split_type)
    if not os.path.exists(q_path):
        raise FileNotFoundError(f"Missing LaMP questions file: {q_path}")
    questions = read_json(q_path)
    golds: dict[str, str] = {}
    output_rows = []
    if os.path.exists(o_path):
        obj = read_json(o_path)
        output_rows = obj.get("golds", obj) if isinstance(obj, dict) else obj
        for row in output_rows or []:
            golds[str(row.get("id", ""))] = clean_text(row.get("output", ""))
    return questions or [], golds, {"questions_path": q_path, "outputs_path": o_path, "num_output_rows": len(output_rows or [])}


def _field_values(rows: list[dict], candidates: list[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {k: [] for k in candidates}
    for row in rows:
        for key in candidates:
            if key in row and not isinstance(row.get(key), (list, dict)):
                val = clean_text(row.get(key))
                if val:
                    out[key].append(val)
    return {k: v for k, v in out.items() if v}


def _primary_field(field_values: dict[str, list[str]], ordered: list[str]) -> Optional[str]:
    if not field_values:
        return None
    for key in ordered:
        if key in field_values:
            return key
    return max(field_values, key=lambda k: len(field_values[k]))


def _history_field(rows: list[dict]) -> Optional[str]:
    for key in HISTORY_CANDIDATES:
        if any(isinstance(row.get(key), list) for row in rows):
            return key
    return None


def _history_items(rows: list[dict], field: Optional[str]) -> list[dict]:
    if not field:
        return []
    items = []
    for row in rows:
        for item in row.get(field, []) or []:
            if isinstance(item, dict):
                items.append(item)
    return items


def _history_text(item: dict) -> str:
    vals = []
    for key in ("input", "text", "abstract", "title", "category", "score", "output", "label"):
        if key in item and not isinstance(item.get(key), (list, dict)):
            vals.append(clean_text(item.get(key)))
    return " ".join(x for x in vals if x)


def _has_answer_label(items: list[dict]) -> bool:
    label_keys = {"output", "label", "score", "category", "title"}
    return any(bool(label_keys & set(item.keys())) for item in items)


def _has_timestamp_or_order(items: list[dict]) -> bool:
    order_keys = {"timestamp", "date", "time", "created_at", "order"}
    return any(bool(order_keys & set(item.keys())) for item in items)


def _has_history_id(items: list[dict]) -> bool:
    return any("id" in item or "history_id" in item for item in items)


def _output_schema(task: str, rows: list[dict], golds: dict[str, str], normalized: list[dict]) -> dict:
    raw_outputs = list(golds.values()) or [clean_text(x.get("target", "")) for x in normalized]
    raw_outputs = [x for x in raw_outputs if x]
    field_values = _field_values([{ "output": v } for v in raw_outputs], OUTPUT_CANDIDATES)
    unique = sorted(set(raw_outputs))
    freq = Counter(raw_outputs).most_common(20)
    numeric = []
    for x in raw_outputs:
        try:
            numeric.append(float(x))
        except Exception:
            pass
    is_rating = bool(raw_outputs) and len(numeric) == len(raw_outputs) and set(str(int(x)) for x in numeric) <= {"1", "2", "3", "4", "5"}
    avg_len = mean([len(x) for x in raw_outputs]) if raw_outputs else 0
    is_generation = bool(raw_outputs) and (len(unique) > 50 or avg_len > 30) and not is_rating
    is_classification = bool(raw_outputs) and not is_generation and len(unique) <= max(30, len(raw_outputs) * 0.5)
    out = {
        "output_fields_detected": list(field_values.keys()) or (["target"] if raw_outputs else []),
        "primary_output_field": "output" if raw_outputs else None,
        "label_examples": unique[:20],
        "num_unique_labels_checked": len(unique),
        "label_space_detected": unique[:100] if is_classification or is_rating else [],
        "label_frequency_top20": [{"label": k, "count": v} for k, v in freq] if is_classification or is_rating else [],
        "rating_value_distribution": {str(k): v for k, v in Counter(raw_outputs).items()} if is_rating else {},
        "target_text_length_stats": _len_stats(raw_outputs),
        "is_classification_like": is_classification,
        "is_generation_like": is_generation,
        "is_rating_like": is_rating,
    }
    if not raw_outputs:
        out["schema_warning"] = "No output/gold labels found for checked samples"
    return out


def _detect_task_type(task: str, output_schema: dict, rows: list[dict]) -> dict:
    evidence = []
    query_text = " ".join(clean_text(r.get("input", r.get("query", ""))).lower() for r in rows[:20])
    if output_schema.get("is_rating_like"):
        evidence.append("outputs are numeric ratings in the range 1-5")
        return {"detected_task_type": "rating_regression", "confidence": "high", "evidence": evidence}
    if "paraphrase" in query_text or normalize_task(task) == "LaMP-7":
        evidence.append("input instruction asks for paraphrasing")
        evidence.append("targets are free-form tweet text")
        return {"detected_task_type": "paraphrasing", "confidence": "high", "evidence": evidence}
    if output_schema.get("is_classification_like"):
        evidence.append(f"output label space has {output_schema.get('num_unique_labels_checked')} unique short labels")
        evidence.append("outputs are categorical strings or identifiers")
        return {"detected_task_type": "classification", "confidence": "high", "evidence": evidence}
    if output_schema.get("is_generation_like"):
        evidence.append("targets are mostly unique free-form texts")
        evidence.append("average target length is generation-like")
        return {"detected_task_type": "generation", "confidence": "high", "evidence": evidence}
    return {"detected_task_type": "unknown", "confidence": "low", "evidence": ["no stable schema signal found"]}


def _leakage_checks(rows: list[dict], golds: dict[str, str], history_field: Optional[str]) -> dict:
    gold_in_input = 0
    gold_in_history = 0
    self_in_history = 0
    checked = 0
    notes = []
    for row in rows:
        sid = str(row.get("id", ""))
        gold = clean_text(golds.get(sid, ""))
        if not gold:
            continue
        checked += 1
        inp = clean_text(row.get("input", row.get("query", ""))).lower()
        if gold.lower() and gold.lower() in inp:
            gold_in_input += 1
        items = row.get(history_field, []) if history_field else []
        for item in items or []:
            if not isinstance(item, dict):
                continue
            if str(item.get("id", "")) == sid:
                self_in_history += 1
            htext = _history_text(item).lower()
            if gold.lower() and gold.lower() in htext:
                gold_in_history += 1
                break
    if gold_in_input:
        notes.append("Gold label appears in current input for some samples; for closed-label tasks this may be expected because label choices are listed in the instruction.")
    if self_in_history:
        notes.append("Some history item ids match current sample ids; inspect possible self-history leakage.")
    return {
        "samples_with_gold_checked": checked,
        "gold_string_in_current_input_count": gold_in_input,
        "gold_string_in_current_input_rate": round(gold_in_input / max(1, checked), 4),
        "gold_string_in_history_count": gold_in_history,
        "gold_string_in_history_rate": round(gold_in_history / max(1, checked), 4),
        "current_sample_id_in_own_history_count": self_in_history,
        "label_leakage_risk": bool(self_in_history),
        "notes": notes,
    }


def _history_schema(rows: list[dict], max_examples: int = 5) -> dict:
    field = _history_field(rows)
    counts = [len(row.get(field, []) or []) if field else 0 for row in rows]
    items = _history_items(rows, field)
    keys = sorted({k for item in items for k in item.keys()})
    examples = []
    for idx, item in enumerate(items[:max_examples]):
        hid = item.get("id", item.get("history_id", f"h{idx}"))
        examples.append({
            "history_id": str(hid),
            "fields": {k: truncate(v) for k, v in item.items() if not isinstance(v, (list, dict))},
        })
    return {
        "history_field_detected": field,
        "history_item_count_stats": _stats(counts),
        "history_item_fields_detected": keys,
        "history_examples": examples,
        "history_has_answer_label": _has_answer_label(items),
        "history_has_timestamp_or_order": _has_timestamp_or_order(items),
        "history_has_id": _has_history_id(items),
        "history_id_fallback_needed": not _has_history_id(items),
        "history_contains_query_answer_pairs": _has_answer_label(items) and any(k in keys for k in ["input", "text", "abstract"]),
    }


def _input_schema(rows: list[dict]) -> dict:
    field_values = _field_values(rows, INPUT_CANDIDATES)
    primary = _primary_field(field_values, INPUT_CANDIDATES)
    texts = field_values.get(primary, []) if primary else []
    out = {
        "input_fields_detected": list(field_values.keys()),
        "primary_input_field": primary,
        "input_text_examples": [truncate(x) for x in texts[:5]],
        "avg_input_chars": round(mean([len(x) for x in texts]), 4) if texts else 0,
        "avg_input_tokens_estimated": round(mean([token_estimate(x) for x in texts]), 4) if texts else 0,
    }
    if not primary:
        out["schema_warning"] = "Unable to infer primary input field"
    return out


def _example_rows(raw_rows: list[dict], golds: dict[str, str], normalized: list[dict], num_examples: int) -> list[dict]:
    by_id = {str(x.get("id", "")): x for x in normalized}
    out = []
    for raw in raw_rows[:num_examples]:
        sid = str(raw.get("id", ""))
        norm = by_id.get(sid, {})
        profile = raw.get("profile", []) or []
        out.append({
            "id": sid,
            "raw_input": truncate(raw.get("input", raw.get("query", "")), 600),
            "raw_output": truncate(golds.get(sid, norm.get("target", "")), 200),
            "raw_profile_item_count": len(profile),
            "raw_profile_first_item": {k: truncate(v, 300) for k, v in (profile[0] if profile and isinstance(profile[0], dict) else {}).items() if not isinstance(v, (list, dict))},
            "normalized_query": truncate(norm.get("query", ""), 600),
            "normalized_target": truncate(norm.get("target", ""), 200),
            "normalized_history_first_item": {k: truncate(v, 300) for k, v in ((norm.get("profile") or [{}])[0]).items() if not isinstance(v, (list, dict))} if norm.get("profile") else {},
        })
    return out


def audit_task_schema(task: str, cfg: dict) -> dict:
    task = normalize_task(task)
    split = cfg.get("split", "dev")
    split_type = cfg.get("split_type", "user")
    data_root = cfg.get("data_root") or cfg.get("data_dir") or os.environ.get("DATA_ROOT", "data")
    max_samples = int(cfg.get("max_samples_per_task", 100) or 100)
    num_examples = int(cfg.get("num_examples_to_save", 5) or 5)

    raw_rows_all, golds_all, paths = _load_raw_task(data_root, task, split, split_type)
    raw_rows = raw_rows_all[:max_samples]
    golds = {str(row.get("id", "")): golds_all.get(str(row.get("id", "")), "") for row in raw_rows}
    normalized = load_lamp_samples({
        "task": task,
        "split": split,
        "split_type": split_type,
        "data_root": data_root,
        "max_samples": max_samples,
    })
    history = _history_schema(raw_rows, max_examples=num_examples)
    output = _output_schema(task, raw_rows, golds, normalized)
    detected = _detect_task_type(task, output, raw_rows)
    users = [str(r.get("user_id", r.get("id", ""))) for r in raw_rows]
    basic = {
        "task": task,
        "split": split,
        "split_type": split_type,
        "data_root": data_root,
        "questions_path": paths.get("questions_path"),
        "outputs_path": paths.get("outputs_path"),
        "num_samples_available": len(raw_rows_all),
        "num_samples_checked": len(raw_rows),
        "num_unique_users_checked": len(set(users)),
        "avg_history_items_per_sample": history["history_item_count_stats"]["avg"],
        "min_history_items_per_sample": history["history_item_count_stats"]["min"],
        "max_history_items_per_sample": history["history_item_count_stats"]["max"],
    }
    return {
        "task": task,
        "basic_metadata": basic,
        "input_schema": _input_schema(raw_rows),
        "output_schema": output,
        "history_schema": history,
        "task_type_detection": detected,
        "label_leakage_checks": _leakage_checks(raw_rows, golds, history.get("history_field_detected")),
        "examples": _example_rows(raw_rows, golds, normalized, num_examples),
    }

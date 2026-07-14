"""LaMP data loader for model-level KV-cache baseline experiments."""
from __future__ import annotations

import os
import re
import json
from typing import Dict, List, Optional

from src.utils.io import read_json, read_jsonl


TASK_TYPES = {
    "LaMP-1": "classification",
    "LaMP-2": "classification",
    "LaMP-3": "rating_regression",
    "LaMP-4": "generation",
    "LaMP-5": "generation",
    "LaMP-7": "paraphrasing",
}

LAMP2_CATEGORIES = [
    "women", "religion", "politics", "style & beauty", "entertainment",
    "culture & arts", "sports", "science & technology", "travel", "business",
    "crime", "education", "healthy living", "parents", "food & drink",
]


def normalize_task(task: str) -> str:
    s = str(task).strip().lower().replace("_", "").replace("-", "").replace(" ", "")
    if s.startswith("lamp"):
        s = s[4:]
    if not s.isdigit():
        raise ValueError(f"Cannot parse LaMP task from {task!r}")
    return f"LaMP-{int(s)}"


def task_type(task: str) -> str:
    task = normalize_task(task)
    return TASK_TYPES.get(task, "generation")


def _clean(x) -> str:
    s = "" if x is None else str(x).strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in {'"', "'"}:
        s = s[1:-1]
    return re.sub(r"\s+", " ", s).strip()


def normalize_lamp2_label(x: str) -> str:
    s = _clean(x).lower()
    aliases = {
        "arts & culture": "culture & arts",
        "culture and arts": "culture & arts",
        "arts and culture": "culture & arts",
        "food and drink": "food & drink",
        "science and technology": "science & technology",
        "style and beauty": "style & beauty",
    }
    return aliases.get(s, s)


def _entry(input_text: str, output_text: str, timestamp: int) -> dict:
    inp = _clean(input_text)
    out = _clean(output_text)
    return {"input": inp, "output": out, "text": f"{inp} => {out}".strip(), "timestamp": timestamp}


def _adapt_profile_item(task: str, item: dict, ts: int) -> dict:
    task = normalize_task(task)
    real_ts = item.get("timestamp", item.get("date", ts))
    try:
        ts_val = int(real_ts)
    except Exception:
        ts_val = ts
    if task == "LaMP-1":
        title = _clean(item.get("title", item.get("input", "")))
        abstract = _clean(item.get("abstract", item.get("text", "")))
        text = f"title: {title} abstract: {abstract}".strip()
        return {"input": text, "output": _clean(item.get("output", "")), "text": text, "timestamp": ts_val, "id": str(item.get("id", ""))}
    if task == "LaMP-2":
        title = _clean(item.get("title", ""))
        body = _clean(item.get("text", item.get("input", "")))
        cat = normalize_lamp2_label(item.get("category", item.get("output", "")))
        return _entry(f"title: {title} text: {body}", cat, ts_val)
    if task == "LaMP-3":
        return _entry(f"review: {_clean(item.get('text', item.get('input', '')))}", item.get("score", item.get("output", "")), ts_val)
    if task == "LaMP-4":
        return _entry(f"article: {_clean(item.get('text', item.get('input', '')))}", item.get("title", item.get("output", "")), ts_val)
    if task == "LaMP-5":
        return _entry(f"abstract: {_clean(item.get('abstract', item.get('input', '')))}", item.get("title", item.get("output", "")), ts_val)
    return _entry(item.get("input", item.get("text", "")), item.get("output", ""), ts_val)


def _normalize_sample(task: str, row: dict, gold: Optional[str] = None) -> dict:
    task = normalize_task(task)
    sid = str(row.get("id", row.get("query_id", "")))
    raw_profile = row.get("profile", []) or []
    profile = []
    for i, item in enumerate(raw_profile):
        if not isinstance(item, dict):
            profile.append(_adapt_profile_item(task, {}, i))
            continue
        if task == "LaMP-1" and ("title" in item or "abstract" in item):
            profile.append(_adapt_profile_item(task, item, i))
            continue
        if task == "LaMP-2" and ("category" in item or "title" in item):
            profile.append(_adapt_profile_item(task, item, i))
            continue
        if {"text", "input", "output"} & set(item.keys()):
            ts = item.get("timestamp", i)
            profile.append({
                "text": _clean(item.get("text", f"{item.get('input', '')} => {item.get('output', '')}")),
                "input": _clean(item.get("input", item.get("text", ""))),
                "output": _clean(item.get("output", item.get("label", item.get("score", "")))),
                "timestamp": int(ts) if str(ts).isdigit() else i,
            })
        else:
            profile.append(_adapt_profile_item(task, item, i))
    target = _clean(row.get("target", gold or row.get("output", "")))
    if task == "LaMP-2":
        target = normalize_lamp2_label(target)
    return {
        "id": sid,
        "user_id": str(row.get("user_id", sid)),
        "query": _clean(row.get("query", row.get("input", ""))),
        "profile": profile,
        "target": target,
        "task_type": task_type(task),
    }


def _lamp_dir_paths(data_root: str, task: str, split: str, split_type: str):
    dname = normalize_task(task).replace("-", "_")
    base = os.path.join(data_root, split_type, dname, split)
    return os.path.join(base, f"{split}_questions.json"), os.path.join(base, f"{split}_outputs.json")


def _read_json_array_prefix(path: str, max_items: int) -> List[dict]:
    """Read the first N objects from a top-level JSON array without loading the file."""
    if not max_items:
        return read_json(path)
    decoder = json.JSONDecoder()
    rows: List[dict] = []
    buf = ""
    in_array = False
    with open(path, "r", encoding="utf-8") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk and not buf:
                break
            buf += chunk
            while True:
                s = buf.lstrip()
                if not in_array:
                    if not s:
                        buf = s
                        break
                    if s[0] != "[":
                        return read_json(path)[:max_items]
                    in_array = True
                    buf = s[1:]
                    continue
                s = buf.lstrip()
                if not s:
                    buf = s
                    break
                if s[0] == "]":
                    return rows
                if s[0] == ",":
                    buf = s[1:]
                    continue
                try:
                    obj, end = decoder.raw_decode(s)
                except json.JSONDecodeError:
                    buf = s
                    break
                rows.append(obj)
                if len(rows) >= max_items:
                    return rows
                buf = s[end:]
            if not chunk:
                break
    return rows


def _load_from_lamp_dir(data_root: str, task: str, split: str, split_type: str, max_samples: int) -> List[dict]:
    q_path, o_path = _lamp_dir_paths(data_root, task, split, split_type)
    questions = _read_json_array_prefix(q_path, max_samples)
    golds: Dict[str, str] = {}
    if os.path.exists(o_path):
        out = read_json(o_path)
        rows = out.get("golds", out) if isinstance(out, dict) else out
        for g in rows or []:
            golds[str(g.get("id"))] = _clean(g.get("output", ""))
    samples = []
    for row in questions:
        sid = str(row.get("id", ""))
        samples.append(_normalize_sample(task, row, golds.get(sid)))
        if max_samples and len(samples) >= max_samples:
            break
    return samples


def load_lamp_samples(cfg: dict) -> List[dict]:
    task = normalize_task(cfg.get("task", "LaMP-2"))
    max_samples = int(cfg.get("max_samples", 0) or 0)
    input_path = cfg.get("input_path", "")
    split = cfg.get("split", "dev")
    split_type = cfg.get("split_type", "user")
    data_root = cfg.get("data_root") or cfg.get("data_dir") or ""

    if input_path and os.path.isfile(input_path):
        if input_path.endswith(".jsonl"):
            rows = read_jsonl(input_path)
        else:
            obj = read_json(input_path)
            rows = obj.get("data", obj) if isinstance(obj, dict) else obj
        samples = [_normalize_sample(task, r) for r in rows]
        return samples[:max_samples] if max_samples else samples

    if input_path and os.path.isdir(input_path):
        data_root = input_path
    if data_root and os.path.isdir(data_root):
        return _load_from_lamp_dir(data_root, task, split, split_type, max_samples)

    raise FileNotFoundError(
        "No LaMP data found. Provide data.input_path as json/jsonl or data.data_root/data_dir as LaMP root."
    )


def task_instruction(task: str) -> str:
    task = normalize_task(task)
    if task == "LaMP-2":
        return "Classify the current article into exactly one category from this list: " + ", ".join(LAMP2_CATEGORIES) + ". Return only the category name."
    if task == "LaMP-3":
        return "Predict the user's rating score from 1 to 5. Answer with only one integer."
    if task == "LaMP-4":
        return "Generate one personalized news headline. Answer with only the headline."
    if task == "LaMP-5":
        return "Generate one personalized paper title. Answer with only the title."
    return "Answer the current input using the user profile when helpful."


def _profile_block(task: str, idx: int, p: dict) -> str:
    task = normalize_task(task)
    if task == "LaMP-2":
        return (
            f"[{idx}] History Article: {p.get('input', p.get('text', ''))}\n"
            f"[{idx}] History Category: {normalize_lamp2_label(p.get('output', ''))}"
        )
    return f"[{idx}] Input: {p.get('input', p.get('text', ''))}\n[{idx}] Output: {p.get('output', '')}"


def render_full_profile(profile: List[dict], max_profile_tokens: int, task: str = "LaMP-2") -> str:
    # Conservative word-token proxy for prompt construction only. Debug output
    # records actual tokenizer counts from the model wrapper.
    rows = sorted(profile, key=lambda p: int(p.get("timestamp", 0)) if str(p.get("timestamp", "0")).isdigit() else 0)
    lines = []
    budget = max(1, int(max_profile_tokens))
    used = 0
    for i, p in enumerate(rows, start=1):
        block = _profile_block(task, i, p)
        toks = len(block.split())
        if lines and used + toks > budget:
            break
        lines.append(block)
        used += toks
        if used >= budget:
            break
    return "\n\n".join(lines) if lines else "(no profile provided)"


def build_prompt(sample: dict, task: str, max_profile_tokens: int, selector: str = "full_profile") -> str:
    task = normalize_task(task)
    selector = selector or "full_profile"
    instruction = task_instruction(task)
    if selector == "no_profile":
        return (
            f"[Current Input]\n{sample.get('query', '')}\n\n"
            f"[Instruction]\n{instruction}\n\n"
            "[Answer]\n"
        )
    if selector != "full_profile":
        raise ValueError(f"Unknown prompt selector: {selector}")
    profile_text = render_full_profile(sample.get("profile", []), max_profile_tokens, task=task)
    return (
        "[Task]\n"
        "Use the user history only as labeled examples of this user's past behavior. "
        "Do not copy a history label unless it matches the current article.\n\n"
        f"[User History]\n{profile_text}\n\n"
        f"[Current Input]\n{sample.get('query', '')}\n\n"
        f"[Instruction]\n{instruction}\n\n"
        "[Answer]\n"
    )

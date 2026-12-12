from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .common import sha256_text


TASKS = ("LaMP-1", "LaMP-3", "LaMP-5")
SYSTEM_PROMPT = "You are a helpful assistant. Follow the current task output format exactly."
SERIALIZER_VERSION = "lamp-history-document-v1"
TASK_TEMPLATE_VERSION = "lamp-current-task-v1"
CHAT_SEGMENT_VERSION = "qwen2-explicit-segment-v1"


@dataclass(frozen=True)
class SplitData:
    task: str
    questions: list[dict[str, Any]]
    gold_by_id: dict[str, str]


def task_number(task: str) -> int:
    if task not in TASKS:
        raise ValueError(f"Unsupported task: {task}")
    return int(task.split("-")[1])


def source_paths(data_root: str | Path, family: str, task: str, split: str) -> tuple[Path, Path]:
    root = Path(data_root) / family / f"LaMP_{task_number(task)}" / split
    return root / f"{split}_questions.json", root / f"{split}_outputs.json"


def load_split(data_root: str | Path, family: str, task: str, split: str) -> SplitData:
    questions_path, outputs_path = source_paths(data_root, family, task, split)
    with questions_path.open(encoding="utf-8") as handle:
        questions = json.load(handle)
    with outputs_path.open(encoding="utf-8") as handle:
        outputs = json.load(handle)
    if not isinstance(questions, list) or not isinstance(outputs, dict) or not isinstance(outputs.get("golds"), list):
        raise ValueError(f"Unexpected LaMP schema for {task} {family}/{split}")
    gold_by_id = {str(row["id"]): str(row["output"]) for row in outputs["golds"]}
    qids = [str(row["id"]) for row in questions]
    if len(qids) != len(set(qids)) or set(qids) != set(gold_by_id):
        raise ValueError(f"Question/output identity mismatch for {task}")
    declared = str(outputs.get("task", "")).replace("_", "-")
    if declared and declared != task:
        raise ValueError(f"Declared task {declared} does not match {task}")
    return SplitData(task=task, questions=questions, gold_by_id=gold_by_id)


def _raw_text(value: Any) -> str:
    return "" if value is None else str(value).replace("\r\n", "\n").replace("\r", "\n")


def history_record_id(sample: dict[str, Any], item: dict[str, Any], index: int) -> str:
    return str(item.get("id") or item.get("history_id") or f"{sample['id']}:history:{index}")


def serialize_history_document(task: str, item: dict[str, Any]) -> str:
    """Serialize one complete source history record without truncation or invented values."""
    if task == "LaMP-1":
        return "[Historical paper]\nTitle: " + _raw_text(item.get("title")) + "\nAbstract: " + _raw_text(item.get("abstract"))
    if task == "LaMP-3":
        return "[Historical review]\nReview: " + _raw_text(item.get("text")) + "\nRating: " + _raw_text(item.get("score"))
    if task == "LaMP-5":
        return "[Historical paper]\nAbstract: " + _raw_text(item.get("abstract")) + "\nTitle: " + _raw_text(item.get("title"))
    raise ValueError(f"Unsupported task: {task}")


def serialized_documents(task: str, sample: dict[str, Any]) -> list[str]:
    profile = sample.get("profile")
    if not isinstance(profile, list):
        raise ValueError(f"Sample {sample.get('id')} profile is not a list")
    return [serialize_history_document(task, item) for item in profile]


def allowed_labels(task: str, sample: dict[str, Any]) -> list[str]:
    if task != "LaMP-1":
        return []
    seen: list[str] = []
    for label in re.findall(r"\[[0-9]+\](?=\s*:)", _raw_text(sample.get("input"))):
        if label not in seen:
            seen.append(label)
    return seen


def current_task_text(task: str, sample: dict[str, Any]) -> str:
    raw = _raw_text(sample.get("input"))
    if task == "LaMP-1":
        labels = allowed_labels(task, sample)
        constraint = "Output exactly one candidate label"
        if labels:
            constraint += " from: " + ", ".join(labels)
        return raw + "\n\n" + constraint + ". Do not explain."
    if task == "LaMP-3":
        return raw + "\n\nOutput exactly one digit from 1, 2, 3, 4, or 5. Do not explain."
    if task == "LaMP-5":
        return raw + "\n\nOutput only the title. Do not explain."
    raise ValueError(f"Unsupported task: {task}")


def render_chat_segment(role: str, content: str) -> str:
    if role not in {"system", "user", "assistant"}:
        raise ValueError(f"Unsupported role: {role}")
    return f"<|im_start|>{role}\n{content}<|im_end|>\n"


def render_query_segment(content: str) -> str:
    return render_chat_segment("user", content) + "<|im_start|>assistant\n"


def messages_for_condition(task: str, sample: dict[str, Any], condition: str) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if condition == "FULL_HISTORY_TEXT":
        messages.extend({"role": "user", "content": doc} for doc in serialized_documents(task, sample))
    elif condition not in {"NO_HISTORY", "FULL_HISTORY_C2KV_R4"}:
        raise ValueError(f"Unknown condition: {condition}")
    messages.append({"role": "user", "content": current_task_text(task, sample)})
    return messages


def normalize_payload(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


def extract_current_payload(task: str, sample: dict[str, Any]) -> str:
    source = _raw_text(sample.get("input"))
    if task == "LaMP-1":
        match = re.search(r'title\s+"([^"]+)"', source, flags=re.IGNORECASE)
        return match.group(1) if match else source
    marker = "review:" if task == "LaMP-3" else "abstract of a paper:"
    index = source.casefold().find(marker)
    return source[index + len(marker):] if index >= 0 else source


def exact_current_history_matches(task: str, sample: dict[str, Any]) -> list[str]:
    current = normalize_payload(extract_current_payload(task, sample))
    matches: list[str] = []
    for index, item in enumerate(sample.get("profile", [])):
        field = item.get("title") if task == "LaMP-1" else item.get("text") if task == "LaMP-3" else item.get("abstract")
        if current and normalize_payload(_raw_text(field)) == current:
            matches.append(history_record_id(sample, item, index))
    return matches


def document_manifest(task: str, sample: dict[str, Any], token_lengths: Iterable[int]) -> list[dict[str, Any]]:
    rows = []
    for index, (item, document, token_count) in enumerate(zip(sample["profile"], serialized_documents(task, sample), token_lengths)):
        rows.append({
            "source_index": index,
            "record_id": history_record_id(sample, item, index),
            "document_sha256": sha256_text(document),
            "document_token_count": int(token_count),
            "source_fields": list(item.keys()),
            "date": item.get("date"),
        })
    return rows

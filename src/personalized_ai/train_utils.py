"""Shared data, training, and evaluation utilities for Personalized AI baselines."""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from statistics import mean
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

from src.data.lamp_loader import (
    build_prompt,
    load_lamp_samples,
    normalize_task,
    render_full_profile,
    task_instruction,
    task_type,
)
from src.evaluation.metrics import classification_metrics, generation_metrics, main_metric, parse_prediction
from src.utils.io import ensure_dir, read_yaml, timestamp_id, write_csv, write_json, write_jsonl
from src.utils.logging import Logger
from src.utils.seed import set_seed


PERSONALIZED_METRIC_FIELDS = [
    "task", "method", "mode", "strict_peft", "placement", "main_score",
    "accuracy", "macro_f1", "rouge_1", "rouge_l", "mae", "rmse",
    "num_target_users", "num_eval_samples", "avg_train_time_per_user",
    "avg_lora_size_mb", "status", "output_dir",
]


@dataclass
class PersonalizedContext:
    cfg: dict
    task: str
    task_kind: str
    output_dir: str
    logger: Logger
    samples: List[dict]
    user_splits: dict


def write_yaml(path: str, obj: dict) -> None:
    import yaml

    ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, allow_unicode=True, sort_keys=False)


def load_config(path: str) -> dict:
    return read_yaml(path)


def load_lamp_samples_for_personalized(data_cfg: Mapping) -> List[dict]:
    cfg = dict(data_cfg)
    split = str(cfg.get("split", "dev"))
    cfg["max_samples"] = 0
    if split.lower() not in {"all", "train_dev_test", "all_splits"}:
        return load_lamp_samples(cfg)
    rows: List[dict] = []
    for sp in ("train", "dev", "test"):
        sp_cfg = dict(cfg)
        sp_cfg["split"] = sp
        for row in load_lamp_samples(sp_cfg):
            row["source_split"] = sp
            rows.append(row)
    return rows


def setup_context(cfg: dict, output_dir: str) -> PersonalizedContext:
    ensure_dir(output_dir)
    log = Logger(os.path.join(output_dir, "logs.txt"))
    set_seed(int(cfg.get("runtime", {}).get("seed", 42)))
    task = normalize_task(cfg.get("data", {}).get("task", "LaMP-2"))
    if task not in {"LaMP-2", "LaMP-3", "LaMP-4", "LaMP-5"}:
        raise ValueError(f"Personalized AI stage currently supports LaMP-2/3/4/5, got {task}")
    data_cfg = dict(cfg.get("data", {}))
    requested_max_samples = int(data_cfg.get("max_samples", 0) or 0)
    load_cfg = dict(data_cfg)
    load_cfg["max_samples"] = 0
    all_samples = load_lamp_samples_for_personalized(load_cfg)
    if not all_samples:
        raise RuntimeError("No LaMP samples loaded for Personalized AI baseline.")
    splits = build_user_splits(all_samples, task, cfg.get("splits", {}))
    samples = limit_samples_for_splits(
        all_samples,
        splits,
        requested_max_samples,
        prefix_len=int(splits.get("id_prefix_len", cfg.get("splits", {}).get("id_prefix_len", 3))),
    )
    write_json(os.path.join(output_dir, "user_splits.json"), splits)
    write_yaml(os.path.join(output_dir, "run_config.yaml"), cfg)
    log.log(f"task={task} samples={len(samples)} users={splits.get('num_users')} output={output_dir}")
    return PersonalizedContext(
        cfg=cfg,
        task=task,
        task_kind=task_type(task),
        output_dir=output_dir,
        logger=log,
        samples=samples,
        user_splits=splits,
    )


def _safe_int_prefix(text: str, prefix_len: int) -> str:
    s = str(text)
    digits = "".join(ch for ch in s if ch.isdigit())
    return digits[:prefix_len] if len(digits) >= prefix_len else (digits or s)


def infer_user_id(sample: Mapping, prefix_len: int = 3) -> str:
    for key in ("user_id", "author_id", "profile_id"):
        val = sample.get(key)
        if val not in (None, "") and str(val) != str(sample.get("id", "")):
            return str(val)
    profile = sample.get("profile") or []
    ids = []
    for item in profile:
        if isinstance(item, Mapping):
            val = item.get("id")
            if val not in (None, ""):
                ids.append(_safe_int_prefix(str(val), prefix_len))
    if ids:
        counts: Dict[str, int] = {}
        for val in ids:
            counts[val] = counts.get(val, 0) + 1
        return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    sid = str(sample.get("id", ""))
    return sid if sid else _safe_int_prefix(sid, prefix_len)


def group_samples_by_user(samples: Sequence[dict], prefix_len: int = 3) -> Dict[str, List[dict]]:
    grouped: Dict[str, List[dict]] = {}
    for sample in samples:
        uid = infer_user_id(sample, prefix_len=prefix_len)
        sample["personalized_user_id"] = uid
        grouped.setdefault(uid, []).append(sample)
    return grouped


def limit_samples_round_robin(samples: Sequence[dict], max_samples: int, prefix_len: int = 3) -> List[dict]:
    if not max_samples or max_samples <= 0 or len(samples) <= max_samples:
        return list(samples)
    grouped = group_samples_by_user(list(samples), prefix_len=prefix_len)
    users = sorted(grouped, key=lambda u: (-len(grouped[u]), u))
    out: List[dict] = []
    offset = 0
    while len(out) < max_samples:
        added = False
        for user in users:
            rows = grouped[user]
            if offset < len(rows):
                out.append(rows[offset])
                added = True
                if len(out) >= max_samples:
                    break
        if not added:
            break
        offset += 1
    return out


def limit_samples_for_splits(samples: Sequence[dict], splits: Mapping, max_samples: int, prefix_len: int = 3) -> List[dict]:
    if not max_samples or max_samples <= 0 or len(samples) <= max_samples:
        return list(samples)
    grouped = group_samples_by_user(list(samples), prefix_len=prefix_len)
    priority_users: List[str] = []
    for key in ("target_users", "sharer_users", "anchor_users", "train_users"):
        for user in splits.get(key, []):
            if user in grouped and user not in priority_users:
                priority_users.append(user)
    for user in sorted(grouped):
        if user not in priority_users:
            priority_users.append(user)
    out: List[dict] = []
    offset = 0
    while len(out) < max_samples:
        added = False
        for user in priority_users:
            rows = grouped.get(user, [])
            if offset < len(rows):
                out.append(rows[offset])
                added = True
                if len(out) >= max_samples:
                    break
        if not added:
            break
        offset += 1
    return out


def build_user_splits(samples: Sequence[dict], task: str, cfg: Mapping) -> dict:
    prefix_len = int(cfg.get("id_prefix_len", 3))
    target_n = int(cfg.get("max_target_users", cfg.get("num_target_users", 0)) or 0)
    sharer_n = int(cfg.get("max_sharer_users", cfg.get("num_sharer_users", 0)) or 0)
    anchor_n = int(cfg.get("max_anchor_users", cfg.get("num_anchor_users", 0)) or 0)
    low_resource_max_history = cfg.get("low_resource_max_history")
    grouped = group_samples_by_user(samples, prefix_len=prefix_len)
    if not grouped:
        raise RuntimeError("Could not infer any users from LaMP samples.")

    user_sources: Dict[str, List[str]] = {}
    for user, rows in grouped.items():
        sources = sorted({str(r.get("source_split", r.get("split", "unknown"))) for r in rows})
        user_sources[user] = sources
    history_counts = {u: history_item_count(grouped[u]) for u in grouped}

    def ranked(users: Iterable[str]) -> List[str]:
        return sorted(set(users), key=lambda u: (-int(history_counts.get(u, 0)), u))

    test_users = [u for u, srcs in user_sources.items() if "test" in srcs]
    non_test_users = [u for u in grouped if u not in set(test_users)]
    if not test_users:
        test_users = list(grouped)
        non_test_users = [u for u in grouped if u not in set(test_users)]

    if target_n <= 0:
        target_n = min(20, max(1, len(test_users) // 5))
    target_users = ranked(test_users)[: min(target_n, len(test_users))]

    support_users = [u for u in ranked(non_test_users) if u not in set(target_users)]
    if sharer_n <= 0:
        sharer_n = min(50, len(support_users))
    sharer_users = support_users[: min(sharer_n, len(support_users))]
    remaining = [u for u in support_users if u not in set(sharer_users)]
    if anchor_n <= 0:
        anchor_n = min(50, len(remaining))
    anchor_users = remaining[: min(anchor_n, len(remaining))]
    train_users = [u for u in support_users if u not in set(sharer_users) | set(anchor_users)]

    if set(target_users) & set(sharer_users):
        raise RuntimeError("target users and sharer users overlap.")
    if set(target_users) & set(anchor_users):
        raise RuntimeError("target users and anchor users overlap.")

    low_resource_users: List[str] = []
    if low_resource_max_history is not None:
        limit = int(low_resource_max_history)
        low_resource_users = [u for u in grouped if history_counts.get(u, 0) <= limit]

    return {
        "task": normalize_task(task),
        "split_strategy": "lamp_user_level_target_test_support_train_dev",
        "id_prefix_len": prefix_len,
        "train_users": train_users,
        "sharer_users": sharer_users,
        "anchor_users": anchor_users,
        "target_users": target_users,
        "low_resource_users": low_resource_users,
        "num_users": len(grouped),
        "user_sources": user_sources,
        "history_item_counts": history_counts,
        "samples_per_user": {u: len(grouped[u]) for u in grouped},
        "target_disjoint_from_sharer": not bool(set(target_users) & set(sharer_users)),
        "target_disjoint_from_anchor": not bool(set(target_users) & set(anchor_users)),
    }


def history_item_count(samples: Sequence[Mapping]) -> int:
    seen = set()
    count = 0
    for sample in samples:
        for item in sample.get("profile") or []:
            if isinstance(item, Mapping):
                item_id = item.get("id")
                if item_id is not None:
                    seen.add(str(item_id))
                else:
                    count += 1
    return len(seen) + count


def samples_for_users(samples: Sequence[dict], users: Iterable[str], prefix_len: int = 2) -> List[dict]:
    wanted = set(str(u) for u in users)
    out = []
    for sample in samples:
        uid = sample.get("personalized_user_id") or infer_user_id(sample, prefix_len=prefix_len)
        if uid in wanted:
            out.append(sample)
    return out


def history_training_rows(samples: Sequence[dict], task: str, max_samples_per_user: Optional[int] = None) -> List[dict]:
    rows = []
    seen = set()
    for sample in samples:
        uid = sample.get("personalized_user_id") or infer_user_id(sample)
        items = sample.get("profile") or []
        if max_samples_per_user:
            items = items[: int(max_samples_per_user)]
        for i, item in enumerate(items):
            key = (uid, item.get("id") if isinstance(item, Mapping) else i)
            if key in seen:
                continue
            seen.add(key)
            if not isinstance(item, Mapping):
                continue
            input_text = str(item.get("input", item.get("text", ""))).strip()
            output_text = str(item.get("output", item.get("category", item.get("score", item.get("title", ""))))).strip()
            if not input_text or not output_text:
                continue
            prompt = (
                f"[Instruction]\n{task_instruction(task)}\n\n"
                f"[Current Input]\n{input_text}\n\n"
                "[Answer]\n"
            )
            rows.append({
                "user_id": uid,
                "prompt": prompt,
                "target": output_text,
                "source": "history_item",
            })
    return rows


def task_adaptation_rows(samples: Sequence[dict], task: str, max_samples_per_user: Optional[int] = None) -> List[dict]:
    rows = []
    per_user: Dict[str, int] = {}
    for sample in samples:
        uid = sample.get("personalized_user_id") or infer_user_id(sample)
        if max_samples_per_user is not None and per_user.get(uid, 0) >= int(max_samples_per_user):
            continue
        prompt = build_prompt(sample, task, max_profile_tokens=1, selector="no_profile")
        rows.append({
            "user_id": uid,
            "prompt": prompt,
            "target": sample.get("target", ""),
            "source": "query",
        })
        per_user[uid] = per_user.get(uid, 0) + 1
    return rows


def evaluate_generation_records(task: str, task_kind: str, records: List[dict]) -> dict:
    preds = [r.get("prediction", "") for r in records]
    golds = [r.get("target", "") for r in records]
    pairs = [(p, g) for p, g in zip(preds, golds) if str(g).strip()]
    if not pairs:
        metrics = {}
    else:
        pp, gg = map(list, zip(*pairs))
        metrics = classification_metrics(pp, gg, task) if task_kind == "classification" else generation_metrics(pp, gg)
    metric_name = main_metric(task_kind)
    row = {
        "main_score": metrics.get(metric_name, 0.0),
        "accuracy": metrics.get("accuracy"),
        "macro_f1": metrics.get("macro_f1"),
        "rouge_1": metrics.get("rouge_1"),
        "rouge_l": metrics.get("rouge_l"),
        "mae": metrics.get("mae"),
        "rmse": metrics.get("rmse"),
    }
    return row


def make_output_root(cfg: Mapping, default_prefix: str = "personalized_ai") -> str:
    out_root = cfg.get("output", {}).get("root", "outputs")
    run_id = cfg.get("output", {}).get("run_id") or os.environ.get("RUN_ID") or f"{default_prefix}_{timestamp_id()}"
    return ensure_dir(os.path.join(out_root, run_id))


def append_metrics(path: str, row: Mapping) -> None:
    existing: List[dict] = []
    if os.path.exists(path):
        import csv

        with open(path, "r", newline="", encoding="utf-8") as f:
            existing = list(csv.DictReader(f))
    existing.append(dict(row))
    write_csv(path, existing, PERSONALIZED_METRIC_FIELDS)


def lora_dir_size_mb(path: str) -> float:
    total = 0
    if os.path.exists(path):
        for root, _, files in os.walk(path):
            for name in files:
                total += os.path.getsize(os.path.join(root, name))
    return round(total / (1024 * 1024), 4)


def average(values: Sequence[float]) -> Optional[float]:
    clean = [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return round(mean(clean), 4) if clean else None


def status_row(
    ctx: PersonalizedContext,
    method: str,
    mode: str,
    strict_peft: bool,
    output_dir: str,
    *,
    placement: str = "",
    records: Optional[List[dict]] = None,
    train_times: Optional[Sequence[float]] = None,
    lora_sizes: Optional[Sequence[float]] = None,
    status: str = "ok",
) -> dict:
    metrics = evaluate_generation_records(ctx.task, ctx.task_kind, records or [])
    row = {
        "task": ctx.task,
        "method": method,
        "mode": mode,
        "strict_peft": bool(strict_peft),
        "placement": placement,
        "main_score": metrics.get("main_score"),
        "accuracy": metrics.get("accuracy"),
        "macro_f1": metrics.get("macro_f1"),
        "rouge_1": metrics.get("rouge_1"),
        "rouge_l": metrics.get("rouge_l"),
        "mae": metrics.get("mae"),
        "rmse": metrics.get("rmse"),
        "num_target_users": len(ctx.user_splits.get("target_users", [])),
        "num_eval_samples": len(records or []),
        "avg_train_time_per_user": average(train_times or []),
        "avg_lora_size_mb": average(lora_sizes or []),
        "status": status,
        "output_dir": output_dir,
    }
    return row


def save_predictions(output_dir: str, records: List[dict]) -> None:
    write_jsonl(os.path.join(output_dir, "predictions.jsonl"), records)


def build_inference_model(model_cfg: Mapping):
    from src.models.hf_lm_wrapper import HFLMWrapper

    return HFLMWrapper(dict(model_cfg))


def generate_with_base_model(ctx: PersonalizedContext, samples: Sequence[dict], method: str, output_dir: str, max_profile_tokens: int) -> List[dict]:
    model = build_inference_model(ctx.cfg.get("model", {}))
    records = []
    for sample in samples:
        prompt = build_prompt(sample, ctx.task, max_profile_tokens=max_profile_tokens, selector="full_profile")
        pred, _ = model.generate_with_policy(prompt, _NoCompressionPolicy())
        parsed = parse_prediction(pred, ctx.task) if ctx.task_kind == "classification" else pred
        records.append({
            "id": sample.get("id"),
            "user_id": sample.get("personalized_user_id") or sample.get("user_id"),
            "method": method,
            "prediction": pred,
            "parsed_prediction": parsed,
            "target": sample.get("target", ""),
        })
    save_predictions(output_dir, records)
    return records


class _NoCompressionPolicy:
    """Tiny adapter so inference_approx can reuse HFLMWrapper without touching KV code."""

    requires_attentions = False

    def __init__(self):
        self.retained_kv_len = 0
        self.expected_num_layers = None
        self.last_debug = None

    def reset(self) -> None:
        self.retained_kv_len = 0
        self.last_debug = None

    def compress_prefill(self, past_key_values, **_: object):
        self.retained_kv_len = _past_len(past_key_values)
        return past_key_values

    def update_decode(self, past_key_values, **_: object):
        self.retained_kv_len = _past_len(past_key_values)
        return past_key_values

    def stats(self) -> dict:
        return {"kv_method": "full_kv_for_personalized_ai_inference_approx"}


def _past_len(past_key_values) -> int:
    try:
        layer = past_key_values[0]
        key = layer[0]
    except Exception:
        layers = getattr(past_key_values, "layers", [])
        if not layers:
            return 0
        layer = layers[0]
        key = getattr(layer, "keys", None)
    if key is None:
        return 0
    return int(key.shape[-2])

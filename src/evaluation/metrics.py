"""Evaluation metrics for LaMP KV-cache baseline experiments."""
from __future__ import annotations

import re
from typing import Dict, List


LAMP2_CATEGORIES = [
    "women", "religion", "politics", "style & beauty", "entertainment",
    "culture & arts", "sports", "science & technology", "travel", "business",
    "crime", "education", "healthy living", "parents", "food & drink",
]


def normalize_lamp2_label(text: str) -> str:
    norm = normalize_text(text)
    aliases = {
        "arts & culture": "culture & arts",
        "arts and culture": "culture & arts",
        "culture and arts": "culture & arts",
        "food and drink": "food & drink",
        "science and technology": "science & technology",
        "style and beauty": "style & beauty",
    }
    return aliases.get(norm, norm)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower()).strip(" .\"'")


def parse_lamp2_label(text: str) -> str:
    norm = normalize_lamp2_label(text)
    for label in LAMP2_CATEGORIES:
        if norm == label:
            return label
    for label in LAMP2_CATEGORIES:
        if re.search(rf"(?<![a-z0-9]){re.escape(label)}(?![a-z0-9])", norm):
            return label
    return norm


def first_rating(text: str) -> str:
    m = re.search(r"[1-5]", str(text))
    return m.group(0) if m else normalize_text(text)


def parse_prediction(text: str, task: str) -> str:
    if task == "LaMP-2":
        return parse_lamp2_label(text)
    if task == "LaMP-3":
        return first_rating(text)
    return normalize_text(text)


def classification_metrics(preds: List[str], golds: List[str], task: str) -> Dict[str, float]:
    p = [parse_prediction(x, task) for x in preds]
    g = [parse_prediction(x, task) for x in golds]
    acc = sum(int(a == b) for a, b in zip(p, g)) / max(1, len(g))
    try:
        from sklearn.metrics import f1_score

        macro_f1 = float(f1_score(g, p, average="macro", zero_division=0))
    except Exception:
        labels = sorted(set(g))
        vals = []
        for lab in labels:
            tp = sum(1 for a, b in zip(p, g) if a == lab and b == lab)
            fp = sum(1 for a, b in zip(p, g) if a == lab and b != lab)
            fn = sum(1 for a, b in zip(p, g) if a != lab and b == lab)
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            vals.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
        macro_f1 = sum(vals) / len(vals) if vals else 0.0
    return {"accuracy": round(acc, 4), "macro_f1": round(macro_f1, 4)}


def generation_metrics(preds: List[str], golds: List[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    try:
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        vals = [scorer.score(g, p)["rougeL"].fmeasure for p, g in zip(preds, golds)]
        out["rouge_l"] = round(sum(vals) / max(1, len(vals)), 4)
    except Exception:
        out["rouge_l"] = 0.0
    try:
        import sacrebleu

        out["bleu"] = round(sacrebleu.corpus_bleu(preds, [golds]).score / 100.0, 4)
    except Exception:
        out["bleu"] = 0.0
    exact = sum(int(normalize_text(p) == normalize_text(g)) for p, g in zip(preds, golds)) / max(1, len(golds))
    out["exact_match"] = round(exact, 4)
    return out


def main_metric(task_type: str) -> str:
    task_type = str(task_type or "").lower()
    if task_type == "classification":
        return "accuracy"
    if task_type in {"rating", "rating_regression", "ordinal_rating"}:
        return "mae"
    return "rouge_l"


def metric_direction(metric_name: str) -> str:
    return "lower_is_better" if str(metric_name).lower() in {"mae", "rmse"} else "higher_is_better"


def metric_direction_for_task(task_type: str) -> str:
    return metric_direction(main_metric(task_type))

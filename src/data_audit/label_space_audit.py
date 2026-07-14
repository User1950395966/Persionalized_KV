"""Label-space and metric mapping audits for LaMP tasks."""
from __future__ import annotations

from src.data.lamp_loader import LAMP2_CATEGORIES, normalize_task, task_type

MOVIE_TAG_LABELS = [
    "sci-fi", "based on a book", "comedy", "action", "twist ending", "dystopia",
    "dark comedy", "classic", "psychology", "fantasy", "romance", "thought-provoking",
    "social commentary", "violence", "true story",
]


def _norms(vals):
    return {str(x).strip().lower() for x in vals if str(x).strip()}


def detect_lamp2_variant(task_audit: dict) -> dict:
    task = task_audit.get("task", "LaMP-2")
    labels = _norms(task_audit.get("output_schema", {}).get("label_space_detected", []))
    movie = set(MOVIE_TAG_LABELS)
    article = set(LAMP2_CATEGORIES)
    movie_overlap = len(labels & movie) / max(1, len(labels))
    article_overlap = len(labels & article) / max(1, len(labels))
    examples = " ".join(task_audit.get("input_schema", {}).get("input_text_examples", [])).lower()
    has_article_signal = any(x in examples for x in ["article", "categories:", "headline", "president", "politics"])
    has_movie_signal = any(x in examples for x in ["movie", "description:", "tags:", "film"])
    evidence = []
    if article_overlap > 0:
        evidence.append("local labels overlap the article/news category label set")
    if movie_overlap == 0:
        evidence.append("local labels do not overlap the movie-tag label set")
    if has_article_signal:
        evidence.append("input examples contain article/news-like text or category instructions")
    if has_movie_signal:
        evidence.append("input examples contain movie/tag-like text")
    if movie_overlap >= 0.5 or (has_movie_signal and movie_overlap > 0.2):
        variant = "movie_tagging"
    elif article_overlap >= 0.3 or has_article_signal:
        variant = "article_or_news_category"
    else:
        variant = "unknown_classification_variant"
    return {
        "task": normalize_task(task),
        "lamp2_variant_detection": {
            "detected_variant": variant,
            "matches_movie_tagging": variant == "movie_tagging",
            "matches_article_category": variant == "article_or_news_category",
            "evidence": evidence,
            "movie_tag_label_overlap": round(movie_overlap, 4),
            "article_category_label_overlap": round(article_overlap, 4),
            "movie_tag_reference_labels": MOVIE_TAG_LABELS,
            "detected_label_space": sorted(labels),
            "proper_comparison_note": (
                "PROPER table uses LaMP-2M movie-tagging variant, while local LaMP-2 may be a different classification variant. "
                "Follow the local dataset schema for prompt construction."
            ) if variant != "movie_tagging" else (
                "Local LaMP-2 matches the movie-tagging variant, so movie-tag prompts are appropriate."
            ),
        },
    }


def recommended_metrics(detected_type: str) -> list[str]:
    if detected_type == "classification":
        return ["accuracy", "macro_f1"]
    if detected_type == "rating_regression":
        return ["mae", "rmse"]
    if detected_type in {"generation", "paraphrasing"}:
        return ["rouge_1", "rouge_l"]
    return []


def current_metrics_for_task(task: str) -> tuple[list[str], str]:
    task = normalize_task(task)
    current_type = task_type(task)
    if current_type == "rating_regression":
        return ["accuracy", "macro_f1", "mae", "rmse"], "mae"
    if current_type == "classification":
        return ["accuracy", "macro_f1"], "accuracy"
    return ["rouge_1", "rouge_l"], "rouge_l"


def audit_metric_mapping(task_audits: list[dict]) -> list[dict]:
    rows = []
    for audit in task_audits:
        task = normalize_task(audit.get("task"))
        detected_type = audit.get("task_type_detection", {}).get("detected_task_type", "unknown")
        rec = recommended_metrics(detected_type)
        cur, main = current_metrics_for_task(task)
        metric_pass = bool(rec) and set(rec).issubset(set(cur)) and (main in rec)
        status = "PASS" if metric_pass else "FAIL"
        note = ""
        if task == "LaMP-3" and not metric_pass:
            note = "LaMP-3 should use MAE/RMSE with MAE as the lower-is-better main metric."
        rows.append({
            "task": task,
            "detected_task_type": detected_type,
            "recommended_metrics": rec,
            "current_metrics": cur,
            "current_main_metric": main,
            "metric_mapping_pass": metric_pass,
            "status": status,
            "note": note,
        })
    return rows

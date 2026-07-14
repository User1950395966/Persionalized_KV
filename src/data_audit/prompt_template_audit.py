"""Audit current prompt/profile templates against local LaMP schemas."""
from __future__ import annotations

from src.data.lamp_loader import normalize_task
from src.prompt_baselines.prompt_templates import detect_lamp2_label_space, task_instruction


def _sample_from_audit(audit: dict) -> dict:
    ex = (audit.get("examples") or [{}])[0]
    return {
        "id": ex.get("id", ""),
        "user_id": ex.get("id", ""),
        "query": ex.get("normalized_query") or ex.get("raw_input", ""),
        "target": ex.get("normalized_target") or ex.get("raw_output", ""),
        "profile": [ex.get("normalized_history_first_item") or ex.get("raw_profile_first_item") or {}],
    }


def _recommended_instruction(task: str, detected_type: str, lamp2_variant: str | None) -> str:
    task = normalize_task(task)
    if task == "LaMP-1":
        return "Choose the reference related to the author's paper. Answer only with [1] or [2]."
    if task == "LaMP-2" and lamp2_variant == "article_or_news_category":
        return "Classify the following article into one of the listed article/news categories. Answer only with the category name."
    if task == "LaMP-2":
        return "Choose the movie tag for the given movie description. Answer only with the tag name."
    if task == "LaMP-3":
        return "Predict the review score on a 1 to 5 scale. Answer only with 1, 2, 3, 4, or 5."
    if task == "LaMP-4":
        return "Generate a headline for the article."
    if task == "LaMP-5":
        return "Generate a title for the paper abstract."
    if task == "LaMP-7":
        return "Paraphrase the given tweet in the user's style. Output only the paraphrase."
    return "Use the local task input and history schema."


def audit_prompt_templates(task_audits: list[dict], lamp2_variant_audit: dict | None = None) -> list[dict]:
    lamp2_variant = None
    if lamp2_variant_audit:
        lamp2_variant = lamp2_variant_audit.get("lamp2_variant_detection", {}).get("detected_variant")
    rows = []
    for audit in task_audits:
        task = normalize_task(audit.get("task"))
        detected_type = audit.get("task_type_detection", {}).get("detected_task_type", "unknown")
        sample = _sample_from_audit(audit)
        cfg = {"lamp2_label_space": "auto"}
        try:
            instr = task_instruction(task, sample, cfg)
        except Exception as exc:
            instr = ""
            rows.append({
                "task": task,
                "current_prompt_template_name": "error",
                "template_matches_local_schema": False,
                "template_uses_movie_tag_assumption": False,
                "template_uses_auto_label_space": task == "LaMP-2",
                "recommended_task_instruction": _recommended_instruction(task, detected_type, lamp2_variant),
                "required_fix": f"template construction raised {type(exc).__name__}: {exc}",
            })
            continue
        low = instr.lower()
        template_name = "generic_fallback"
        matches = False
        uses_movie = "movie" in low or "tag" in low
        uses_auto = task == "LaMP-2"
        required_fix = ""
        if task == "LaMP-1":
            template_name = "lamp1_citation_identification"
            matches = "citation-identification" in low and "candidates:" in low and "answer with only" in low
            required_fix = "" if matches else "Add LaMP-1 citation/reference identification template and history formatting for author papers."
        elif task == "LaMP-2":
            detected_space = detect_lamp2_label_space(sample, cfg)
            if lamp2_variant == "article_or_news_category":
                template_name = "lamp2_auto_category_prompt"
                matches = detected_space == "news_categories" and "category" in low and "article" in low and "movie" not in low
                required_fix = "" if matches else "Use article/category prompt, not movie description/tag prompt."
            elif lamp2_variant == "movie_tagging":
                template_name = "lamp2_auto_movie_tag_prompt"
                matches = detected_space == "movie_tags" and "movie" in low and "tag" in low
                required_fix = "" if matches else "Use movie description/tag prompt, not article/category prompt."
            else:
                template_name = "lamp2_auto_unknown_variant_prompt"
                required_fix = "Review LaMP-2 variant before running main experiments."
        elif task == "LaMP-3":
            template_name = "lamp3_review_rating_prompt"
            matches = "review" in low and "score" in low and "1 to 5" in low
            required_fix = "" if matches else "Use review-rating prompt."
        elif task == "LaMP-4":
            template_name = "lamp4_article_headline_prompt"
            matches = "headline" in low and "article" in low
            required_fix = "" if matches else "Use article-headline generation prompt."
        elif task == "LaMP-5":
            template_name = "lamp5_abstract_title_prompt"
            matches = "abstract" in low and "title" in low
            required_fix = "" if matches else "Use abstract-title generation prompt."
        elif task == "LaMP-7":
            template_name = "lamp7_tweet_paraphrasing"
            first_line = low.splitlines()[0] if low.splitlines() else low
            matches = "rewrite" in first_line and "original tweet" in low and "rewritten tweet" in low and "next tweet" not in low
            required_fix = "" if matches else "Current template asks to write the next tweet; local task asks to paraphrase a tweet."
        rows.append({
            "task": task,
            "current_prompt_template_name": template_name,
            "template_matches_local_schema": matches,
            "template_uses_movie_tag_assumption": uses_movie,
            "template_uses_auto_label_space": uses_auto,
            "current_instruction_preview": instr[:500],
            "recommended_task_instruction": _recommended_instruction(task, detected_type, lamp2_variant),
            "profile_prompt_alignment": _profile_alignment(task, lamp2_variant),
            "required_fix": required_fix,
            "status": "PASS" if matches else "WARN",
        })
    return rows


def _profile_alignment(task: str, lamp2_variant: str | None) -> dict:
    task = normalize_task(task)
    if task == "LaMP-1":
        return {"matches_local_schema": True, "note": "profile prompt summarizes historical papers and citation/reference selection preferences."}
    if task == "LaMP-2":
        return {
            "matches_local_schema": lamp2_variant in {"article_or_news_category", "movie_tagging"},
            "note": "profile_generation.py uses auto label-space detection for article-category vs movie-tag history.",
        }
    if task == "LaMP-7":
        return {"matches_local_schema": True, "note": "profile prompt summarizes tweet style, which is useful for paraphrasing, but task prompt still needs paraphrase wording."}
    return {"matches_local_schema": True, "note": "task-specific profile prompt exists or is not required for audit."}

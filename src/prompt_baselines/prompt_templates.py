"""Task and history prompt templates for prompt-based LaMP baselines."""
from __future__ import annotations

import re
from typing import Iterable, List, Optional

from src.data.lamp_loader import LAMP2_CATEGORIES, normalize_task


LAMP2_MOVIE_TAGS = [
    "sci-fi",
    "based on a book",
    "comedy",
    "action",
    "twist ending",
    "dystopia",
    "dark comedy",
    "classic",
    "psychology",
    "fantasy",
    "romance",
    "thought-provoking",
    "social commentary",
    "violence",
    "true story",
]


def clean_text(text) -> str:
    return re.sub(r"\s+", " ", "" if text is None else str(text)).strip()


def _extract_after(text: str, patterns: Iterable[str]) -> str:
    source = clean_text(text)
    for pattern in patterns:
        m = re.search(pattern, source, flags=re.IGNORECASE | re.DOTALL)
        if m:
            return clean_text(m.group(1))
    return source


def _lamp1_query_and_candidates(query: str) -> tuple[str, List[tuple[str, str]]]:
    source = clean_text(query)
    candidates = [(m.group(1), clean_text(m.group(2))) for m in re.finditer(r"(\[[^\]]+\])\s*:\s*\"([^\"]+)\"", source)]
    if not candidates:
        return source, []
    first = re.search(r"\[[^\]]+\]\s*:\s*\"", source)
    stem = clean_text(source[: first.start()]) if first else source
    stem = re.sub(r"Just answer with .*? without explanation\.?", "", stem, flags=re.IGNORECASE).strip()
    return stem or source, candidates


def query_text_for_task(task: str, sample: dict) -> str:
    task = normalize_task(task)
    query = sample.get("query", sample.get("input", ""))
    if task == "LaMP-1":
        stem, _ = _lamp1_query_and_candidates(query)
        return stem
    if task == "LaMP-2":
        return _extract_after(query, [r"(?:description|article)\s*:\s*(.*)$"])
    if task == "LaMP-3":
        return _extract_after(query, [r"review\s*:\s*(.*)$"])
    if task == "LaMP-4":
        return _extract_after(query, [r"following article\s*:\s*(.*)$", r"article\s*:\s*(.*)$"])
    if task == "LaMP-5":
        return _extract_after(query, [r"abstract(?: of a paper)?\s*:\s*(.*)$"])
    if task == "LaMP-7":
        return _extract_after(query, [r"tweet\s*:\s*(.*)$"])
    return clean_text(query)


def detect_lamp2_label_space(sample: Optional[dict], cfg: Optional[dict] = None) -> str:
    cfg = cfg or {}
    requested = str(cfg.get("lamp2_label_space", "auto")).lower()
    if requested in {"movie", "movie_tag", "movie_tags", "tag", "tags"}:
        return "movie_tags"
    if requested in {"news", "news_category", "news_categories", "category", "categories"}:
        return "news_categories"
    if not sample:
        return "movie_tags"
    query = clean_text(sample.get("query", "")).lower()
    outputs = {clean_text(p.get("output", "")).lower() for p in sample.get("profile", [])}
    if "categories:" in query or outputs & set(LAMP2_CATEGORIES):
        return "news_categories"
    if "tags:" in query or outputs & set(LAMP2_MOVIE_TAGS):
        return "movie_tags"
    return "movie_tags"


def task_instruction(task: str, sample: dict, cfg: Optional[dict] = None) -> str:
    task = normalize_task(task)
    query = query_text_for_task(task, sample)
    if task == "LaMP-1":
        _, candidates = _lamp1_query_and_candidates(sample.get("query", sample.get("input", "")))
        if candidates:
            candidate_text = "\n".join(f"{label}: {text}" for label, text in candidates)
            return (
                "You are given an author's historical papers and a current citation-identification query.\n"
                "Select the most appropriate citation/reference for the current query from the candidate options.\n"
                "Current query:\n"
                f"{query}\n"
                "Candidates:\n"
                f"{candidate_text}\n"
                "Answer with only the correct candidate label. Do not explain.\n"
                "Answer:"
            )
        return (
            "Identify the most appropriate citation/reference for the following query.\n"
            f"{query}\n"
            "Answer with only the citation/reference label. Do not explain.\n"
            "Answer:"
        )
    if task == "LaMP-2":
        label_space = detect_lamp2_label_space(sample, cfg)
        if label_space == "news_categories":
            return (
                "Which category does this article relate to among the following categories? "
                "Just answer with the category name without further explanation.\n"
                f"categories: [{', '.join(LAMP2_CATEGORIES)}]\n"
                f"article: {query}\n"
                "Category:"
            )
        return (
            "Which tag does this movie relate to among the following tags? "
            "Just answer with the tag name without further explanation.\n"
            f"tags: [{', '.join(LAMP2_MOVIE_TAGS)}]\n"
            f"description: {query}\n"
            "Tag:"
        )
    if task == "LaMP-3":
        return (
            "What is the score of the following review on a scale of 1 to 5? "
            "Just answer with 1, 2, 3, 4, or 5 without further explanation.\n"
            f"review: {query}\n"
            "Score:"
        )
    if task == "LaMP-4":
        return (
            "Generate a headline for the following article.\n"
            f"Article: {query}\n"
            "Headline:"
        )
    if task == "LaMP-5":
        return (
            "Generate a title for the following abstract of a paper.\n"
            f"Abstract: {query}\n"
            "Title:"
        )
    if task == "LaMP-7":
        return (
            "Rewrite the following tweet in the user's writing style while preserving its original meaning.\n"
            "Only output the rewritten tweet. Do not explain.\n"
            f"Original tweet:\n{query}\n"
            "Rewritten tweet:"
        )
    return f"{query}\nAnswer:"


def history_id(sample: dict, item: dict, idx: int) -> str:
    return str(item.get("id") or item.get("history_id") or f"{sample.get('id', sample.get('user_id', 'sample'))}:h{idx}")


def history_timestamp(item: dict, idx: int) -> int:
    raw = item.get("timestamp", item.get("date", idx))
    try:
        return int(raw)
    except Exception:
        return idx


def history_input_text(item: dict) -> str:
    return clean_text(item.get("input", item.get("text", "")))


def history_output_text(item: dict) -> str:
    return clean_text(item.get("output", item.get("label", item.get("score", ""))))


def _format_lamp1_history_paper(item: dict) -> str:
    title = clean_text(item.get("title", ""))
    abstract = clean_text(item.get("abstract", ""))
    text = clean_text(item.get("input", item.get("text", "")))
    if not title and text:
        m = re.search(r"title:\s*(.*?)\s+abstract:\s*(.*)$", text, flags=re.IGNORECASE | re.DOTALL)
        if m:
            title = clean_text(m.group(1))
            abstract = clean_text(m.group(2))
        else:
            abstract = text
    lines = ["Historical paper:"]
    if title:
        lines.append(f"Title: {title}")
    if abstract:
        lines.append(f"Abstract: {abstract}")
    if len(lines) == 1:
        lines.append("Paper content: (empty historical paper record)")
    return "\n".join(lines)


def format_history_pair(task: str, item: dict, cfg: Optional[dict] = None, sample: Optional[dict] = None) -> str:
    task = normalize_task(task)
    inp = history_input_text(item)
    out = history_output_text(item)
    if task == "LaMP-1":
        return _format_lamp1_history_paper(item)
    if task == "LaMP-2":
        label_space = detect_lamp2_label_space(sample, cfg)
        if label_space == "news_categories":
            return f"Article: {inp}\nUser category: {out}"
        return f"Movie description: {inp}\nUser tag: {out}"
    if task == "LaMP-3":
        return f"Review: {inp}\nUser score: {out}"
    if task == "LaMP-4":
        return f"Article: {inp}\nUser headline: {out}"
    if task == "LaMP-5":
        return f"Abstract: {inp}\nUser title: {out}"
    if task == "LaMP-7":
        if out:
            return f"Original tweet: {inp}\nUser paraphrase: {out}"
        return f"User historical tweet: {inp}"
    return f"Input: {inp}\nOutput: {out}"


def word_truncate(text: str, max_tokens: Optional[int]) -> str:
    text = clean_text(text)
    if not max_tokens:
        return text
    words = text.split()
    limit = max(1, int(max_tokens))
    if len(words) <= limit:
        return text
    return " ".join(words[:limit])


def render_history(
    task: str,
    sample: dict,
    selected: List[dict],
    cfg: Optional[dict] = None,
    max_tokens: Optional[int] = None,
) -> str:
    blocks = [format_history_pair(task, row["item"], cfg=cfg, sample=sample) for row in selected]
    if not blocks:
        return ""
    if not max_tokens:
        return "\n\n".join(blocks)
    kept = []
    used = 0
    for block in blocks:
        words = block.split()
        if kept and used + len(words) > int(max_tokens):
            break
        if used + len(words) > int(max_tokens):
            kept.append(" ".join(words[: max(1, int(max_tokens) - used)]))
            break
        kept.append(block)
        used += len(words)
    return "\n\n".join(kept)


def build_instruction_prompt(task: str, sample: dict, cfg: Optional[dict] = None, history_text: str = "") -> str:
    instruction = task_instruction(task, sample, cfg)
    if history_text.strip():
        return f"### User History\n{history_text}\n\n### User Instruction\n{instruction}"
    return f"### User Instruction\n{instruction}"


def build_pag_prompt(task: str, sample: dict, cfg: Optional[dict], profile: str, history_text: str = "") -> str:
    instruction = task_instruction(task, sample, cfg)
    return (
        "### User Profile\n"
        f"{profile.strip() or '(empty profile)'}\n\n"
        "### User History\n"
        f"{history_text.strip() or '(no retrieved or selected history)'}\n\n"
        "### User Instruction\n"
        f"{instruction}"
    )


def build_proper_style_pag_prompt(task: str, sample: dict, cfg: Optional[dict], profile: str, history_text: str = "") -> str:
    instruction = task_instruction(task, sample, cfg)
    return (
        "[User Profile]\n"
        f"{profile.strip() or '(empty profile)'}\n\n"
        "[Relevant User History]\n"
        f"{history_text.strip() or '(no retrieved history item)'}\n\n"
        "[Current Task]\n"
        f"{instruction}\n\n"
        "[Instruction]\n"
        "Use the user profile as soft personalization context. "
        "Use the retrieved history only as supporting context. "
        "Do not blindly copy the user's majority label or historical outputs. "
        "Make the final prediction primarily from the current input. "
        "Answer with only the requested output and do not explain.\n"
        "Final answer:"
    )

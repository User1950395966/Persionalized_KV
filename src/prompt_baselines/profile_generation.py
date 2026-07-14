"""PAG user profile generation and cache handling."""
from __future__ import annotations

import os
from datetime import datetime
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Tuple

from src.data.lamp_loader import normalize_task
from src.kv.full_kv import FullKVPolicy
from src.prompt_baselines.prompt_templates import (
    clean_text,
    detect_lamp2_label_space,
    format_history_pair,
    history_output_text,
    render_history,
)
from src.utils.io import ensure_dir, read_jsonl, write_jsonl


def profile_cache_path(cfg: dict, run_root: str, task: str) -> str:
    explicit = cfg.get("profile_cache_path")
    if explicit:
        return explicit if os.path.isabs(str(explicit)) else os.path.join(run_root, str(explicit))
    return os.path.join(run_root, "profiles", normalize_task(task), "user_profiles.jsonl")


def load_cached_profiles(path: str) -> Dict[str, dict]:
    if not path or not os.path.exists(path):
        return {}
    rows = read_jsonl(path)
    out = {}
    for row in rows:
        user_id = str(row.get("user_id", ""))
        if user_id:
            row = dict(row)
            row["is_cached"] = True
            out[user_id] = row
    return out


def _history_rows(sample: dict) -> List[dict]:
    return [{"index": i, "id": str(item.get("id") or f"{sample.get('id', sample.get('user_id', 'sample'))}:h{i}"), "item": item} for i, item in enumerate(sample.get("profile", []) or [])]


def _history_text(task: str, sample: dict, cfg: dict, max_tokens: int = 2048) -> str:
    return render_history(task, sample, _history_rows(sample), cfg=cfg, max_tokens=max_tokens)


def build_profile_prompt(task: str, user_id: str, sample: dict, cfg: dict) -> str:
    task = normalize_task(task)
    profile_style = str(cfg.get("profile_style", cfg.get("profile_method", "majority"))).lower()
    history = _history_text(task, sample, cfg, max_tokens=int(cfg.get("profile_history_tokens", 2048) or 2048))
    if task == "LaMP-1":
        if profile_style in {"rich", "proper_style_pag", "proper"}:
            instruction = (
                "Based on the author's historical papers, write a rich author profile for personalized citation identification. "
                "Summarize historical papers' topics, venues if inferable, abstracts, research areas, terminology, methods, and citation-related interests when safely inferable. "
                "Do not fabricate historical citation decisions. Do not write that the user cited a paper unless the data explicitly says so. "
                "Do not predict the current answer label. Use concise bullet-style natural language."
            )
        else:
            instruction = (
                "Based on the author's historical papers, summarize the author's research topics and paper-content patterns. "
                "Focus on recurring areas, methods, venues, terminology, and title/abstract themes that may help interpret citation context. "
                "Do not invent historical citation decisions and do not predict the current answer label. Output a concise author-paper profile."
            )
    elif task == "LaMP-2":
        if detect_lamp2_label_space(sample, cfg) == "news_categories":
            if profile_style in {"rich", "proper_style_pag", "proper"}:
                instruction = (
                    "Based on the user's past article-category history, write a rich user profile for personalized article classification. "
                    "Do not only output the majority category. Include frequent categories with approximate counts or proportions; "
                    "less frequent but observed categories; topic/content tendencies reflected in historical titles or snippets; "
                    "classification bias or preference patterns; and possible mixed/confusable categories when the history is diverse. "
                    "End with this caution: use this profile as soft personalization context, but classify the current article primarily from its content."
                )
            else:
                instruction = (
                    "Based on the user's past article-category history, identify the category this user most often assigns or prefers. "
                    "Output one concise line in this form:\n"
                    "most popular category: <category>"
                )
        else:
            if profile_style in {"rich", "proper_style_pag", "proper"}:
                instruction = (
                    "Based on the user's past movie-tag history, write a rich user profile. Include frequent tags with counts, "
                    "less frequent observed tags, content preferences, and a caution to use the profile as soft context while judging the current movie description."
                )
            else:
                instruction = (
                    "Based on the user's past movie-tag history, identify the tag this user most often assigns or prefers. "
                    "Output one concise line in this form:\n"
                    "most popular tag: <tag>"
                )
    elif task == "LaMP-3":
        if profile_style in {"rich", "proper_style_pag", "proper"}:
            instruction = (
                "Based on the user's past review-rating history, write a rich rating profile. Include rating distribution if inferable, "
                "high/low rating bias, product aspects or topics associated with positive and negative ratings, and how strongly the user deviates from neutral ratings. "
                "Use the profile as soft context; do not predict the current rating directly."
            )
        else:
            instruction = (
                "Based on the user's past review-rating history, summarize the score this user usually gives to positive and negative reviews. "
                "Output one concise line in this form:\n"
                "most common positive score: <score>, most common negative score: <score>"
            )
    elif task == "LaMP-4":
        instruction = (
            "Based on the author's historical article-headline pairs, summarize this author's concrete headline templates, wording style, "
            "length tendency, tone, recurring entities or domains, and title habits. Avoid generic statements; describe specific patterns."
        )
    elif task == "LaMP-5":
        instruction = (
            "Based on the author's historical abstract-title pairs, summarize this author's paper-title templates, topic domains, phrase structure, "
            "length tendency, use of subtitles, and recurring technical wording. Output a concise but specific style profile."
        )
    elif task == "LaMP-7":
        instruction = (
            "Based on the user's historical tweets, summarize the user's writing style for tweet paraphrasing. "
            "Focus on wording, tone, punctuation, capitalization, emoji usage, hashtag usage, sentence length, and informal expressions. "
            "Do not include private information. Output a concise style profile."
        )
    else:
        instruction = "Summarize the user's stable preferences from the history."
    return (
        f"Generate a natural language user profile for {task}.\n"
        f"User ID: {user_id}\n\n"
        f"{instruction}\n\n"
        "User History:\n"
        f"{history or '(no history)'}\n\n"
        "User Profile:"
    )


def _most_common(values: Iterable[str]) -> str:
    vals = [clean_text(v) for v in values if clean_text(v)]
    if not vals:
        return "unknown"
    return Counter(vals).most_common(1)[0][0]



def _label_distribution(values: Iterable[str]) -> Counter:
    return Counter(clean_text(v).lower() for v in values if clean_text(v))


def _short_snippets(history: List[dict], limit: int = 3) -> str:
    snippets = []
    for item in history[: max(0, limit)]:
        text = clean_text(item.get("input", item.get("text", "")))
        title = clean_text(item.get("title", ""))
        if not title:
            m = __import__("re").search(r"title:\s*(.*?)\s+text:\s*(.*)$", text, flags=__import__("re").IGNORECASE | __import__("re").DOTALL)
            if m:
                title = clean_text(m.group(1))
        snippets.append(title or text[:100])
    return "; ".join(x for x in snippets if x) or "no representative snippets available"


def _rich_lamp2_profile(sample: dict) -> str:
    history = sample.get("profile", []) or []
    counts = _label_distribution(history_output_text(x) for x in history)
    total = sum(counts.values()) or 1
    top = counts.most_common(5)
    top_text = ", ".join(f"{label}: {count}/{total} ({count / total:.0%})" for label, count in top) or "no category history"
    less = [label for label, _ in counts.most_common()[5:10]]
    less_text = ", ".join(less) if less else "none observed beyond the top categories"
    snippets = _short_snippets(history, limit=4)
    mixed = "History is concentrated in a few categories." if len(counts) <= 2 else "History spans multiple categories, so similar article topics may be confusable."
    majority = top[0][0] if top else "unknown"
    return (
        f"Frequent categories: {top_text}.\n"
        f"Primary category prior: {majority}. Less frequent observed categories: {less_text}.\n"
        f"Topic/content tendencies from historical articles: {snippets}.\n"
        f"Classification pattern: user history suggests a bias toward frequent categories, but {mixed}\n"
        "Use this profile as soft personalization context, but classify the current article primarily based on its content."
    )


def heuristic_profile(task: str, sample: dict, cfg: dict) -> str:
    task = normalize_task(task)
    profile_style = str(cfg.get("profile_style", cfg.get("profile_method", "majority"))).lower()
    history = sample.get("profile", []) or []
    if task == "LaMP-1":
        texts = [clean_text(x.get("input", x.get("text", ""))) for x in history if clean_text(x.get("input", x.get("text", "")))]
        if not texts:
            return "citation preference profile from historical author papers"
        words = []
        stop = {"title", "abstract", "the", "and", "for", "with", "from", "this", "that", "using", "based", "paper", "papers"}
        import re
        for text in texts[:50]:
            words.extend(w for w in re.findall(r"[A-Za-z][A-Za-z-]{3,}", text.lower()) if w not in stop)
        common = ", ".join(x for x, _ in Counter(words).most_common(8))
        return f"author historical paper topics: {common or 'historical paper themes'}"
    if task == "LaMP-2":
        if profile_style in {"rich", "proper_style_pag", "proper"} and detect_lamp2_label_space(sample, cfg) == "news_categories":
            return _rich_lamp2_profile(sample)
        label = _most_common(history_output_text(x) for x in history)
        if detect_lamp2_label_space(sample, cfg) == "news_categories":
            return f"most popular category: {label}"
        return f"most popular tag: {label}"
    if task == "LaMP-3":
        pos, neg = [], []
        for item in history:
            try:
                score = int(float(history_output_text(item)))
            except Exception:
                continue
            if score >= 4:
                pos.append(str(score))
            if score <= 2:
                neg.append(str(score))
        return f"most common positive score: {_most_common(pos)}, most common negative score: {_most_common(neg)}"
    if task == "LaMP-4":
        titles = [history_output_text(x) for x in history if history_output_text(x)]
        if not titles:
            return "concise headline style with task-specific wording"
        colon = sum(":" in t for t in titles)
        question = sum(t.endswith("?") for t in titles)
        return f"uses concise article headlines; colon titles in {colon} examples; question headlines in {question} examples"
    if task == "LaMP-5":
        titles = [history_output_text(x) for x in history if history_output_text(x)]
        colon = sum(":" in t for t in titles)
        return f"paper title template with concise noun phrases and {'frequent' if colon else 'occasional'} colon subtitles"
    if task == "LaMP-7":
        tweets = [clean_text(x.get("input", x.get("text", ""))) for x in history if clean_text(x.get("input", x.get("text", "")))]
        if not tweets:
            return "concise tweet paraphrasing style profile"
        exclam = sum("!" in t for t in tweets)
        mentions = sum("@" in t for t in tweets)
        lowercase = sum(t == t.lower() for t in tweets if t)
        return f"tweet style: informal wording; mentions in {mentions} examples; exclamation in {exclam} examples; lowercase-heavy in {lowercase} examples"
    return "concise user style summary from historical examples"


def _generate_with_model(model, prompt: str, max_new_tokens: int) -> str:
    old_max = getattr(model, "max_new_tokens", None)
    model.max_new_tokens = int(max_new_tokens)
    try:
        text, _ = model.generate_with_policy(prompt, FullKVPolicy())
    finally:
        if old_max is not None:
            model.max_new_tokens = old_max
    return clean_text(text)


def _user_samples(samples: List[dict]) -> Dict[str, dict]:
    out = {}
    for sample in samples:
        out.setdefault(str(sample.get("user_id", sample.get("id", ""))), sample)
    return out



def _profile_token_count(profile: str, tokenizer=None) -> int:
    if tokenizer is not None:
        try:
            return int(len(tokenizer(profile, add_special_tokens=False).get("input_ids", [])))
        except Exception:
            pass
    return len(clean_text(profile).split())


def _weak_lamp2_rich_profile(profile: str) -> bool:
    text = clean_text(profile).lower()
    if not text:
        return True
    if text.startswith("most popular category:") and len(text.split()) <= 8:
        return True
    has_counts = bool(__import__("re").search(r"\b\d+\s*/\s*\d+\b|\b\d+%", text))
    has_soft = "soft" in text and "current article" in text
    has_topic = any(k in text for k in ["topic", "content", "historical articles", "tendenc"])
    return not (has_counts and has_soft and has_topic)


def generate_profiles(samples: List[dict], task: str, cfg: dict, run_root: str, model=None) -> Tuple[Dict[str, dict], str]:
    task = normalize_task(task)
    path = profile_cache_path(cfg, run_root, task)
    use_cache = bool(cfg.get("use_profile_cache", True))
    cached = load_cached_profiles(path) if use_cache else {}
    by_user = _user_samples(samples)
    profile_model = str(cfg.get("profile_model") or cfg.get("model_path") or cfg.get("model", "heuristic"))
    profile_method = str(cfg.get("profile_method", cfg.get("profile_style", "majority_profile_pag")))
    profile_style = str(cfg.get("profile_style", profile_method)).lower()
    max_new = int(cfg.get("profile_max_new_tokens", cfg.get("max_profile_tokens", 128)) or 128)

    rows = []
    profiles: Dict[str, dict] = {}
    missing = [user_id for user_id in by_user if user_id not in cached]
    owns_model = False
    profile_model_obj = model
    if missing and profile_model_obj is None and profile_model not in {"", "heuristic"}:
        from src.models.hf_lm_wrapper import HFLMWrapper

        profile_model_obj = HFLMWrapper({
            "path": profile_model,
            "dtype": cfg.get("dtype", "bfloat16"),
            "device": cfg.get("device", "cuda"),
            "max_new_tokens": max_new,
            "temperature": 0.0,
            "top_p": 1.0,
            "do_sample": False,
            "attn_implementation": cfg.get("attn_implementation", "eager"),
        })
        owns_model = True

    try:
        for user_id, sample in by_user.items():
            prompt = build_profile_prompt(task, user_id, sample, cfg)
            cache_hit = user_id in cached
            if cache_hit:
                row = dict(cached[user_id])
                row.setdefault("profile_prompt", prompt)
                row["is_cached"] = True
            else:
                if profile_model_obj is not None and profile_model not in {"", "heuristic"}:
                    profile = _generate_with_model(profile_model_obj, prompt, max_new_tokens=max_new)
                    if not profile:
                        profile = heuristic_profile(task, sample, cfg)
                else:
                    profile = heuristic_profile(task, sample, cfg)
                if task == "LaMP-2" and profile_style in {"rich", "proper_style_pag", "proper"} and _weak_lamp2_rich_profile(profile):
                    repaired = heuristic_profile(task, sample, dict(cfg, profile_style="rich"))
                    profile = f"{profile}\n{repaired}" if clean_text(profile) else repaired
                row = {
                    "task": task,
                    "user_id": user_id,
                    "profile": profile,
                    "profile_prompt": prompt,
                    "num_history_items": len(sample.get("profile", []) or []),
                    "profile_model": profile_model,
                    "is_cached": False,
                }
            profile_text = clean_text(row.get("profile", ""))
            tokenizer = getattr(profile_model_obj, "tokenizer", None)
            row.setdefault("method", profile_method)
            row.setdefault("source_history_count", len(sample.get("profile", []) or []))
            row.setdefault("profile_text", profile_text)
            row.setdefault("profile_token_count", _profile_token_count(profile_text, tokenizer=tokenizer))
            row.setdefault("cache_hit", bool(cache_hit))
            row.setdefault("cache_miss", not bool(cache_hit))
            row.setdefault("timestamp", datetime.now().isoformat(timespec="seconds"))
            profiles[user_id] = row
            rows.append(row)
    finally:
        if owns_model:
            del profile_model_obj
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    ensure_dir(os.path.dirname(os.path.abspath(path)))
    write_jsonl(path, rows)
    return profiles, path

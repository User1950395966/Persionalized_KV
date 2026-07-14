"""Retrieval-augmented personalization prompt baseline."""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import List

from src.prompt_baselines.prompt_templates import (
    build_instruction_prompt,
    history_id,
    history_input_text,
    query_text_for_task,
    render_history,
)


def _tokens(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def _bm25_scores(query: str, docs: List[str], k1: float = 1.5, b: float = 0.75) -> List[float]:
    query_terms = _tokens(query)
    if not docs:
        return []
    doc_terms = [_tokens(doc) for doc in docs]
    avgdl = sum(len(x) for x in doc_terms) / max(1, len(doc_terms))
    df = Counter()
    for toks in doc_terms:
        for term in set(toks):
            df[term] += 1
    n = len(docs)
    scores = []
    for toks in doc_terms:
        tf = Counter(toks)
        dl = len(toks) or 1
        score = 0.0
        for term in query_terms:
            if term not in tf:
                continue
            idf = math.log(1.0 + (n - df[term] + 0.5) / (df[term] + 0.5))
            denom = tf[term] + k1 * (1.0 - b + b * dl / max(avgdl, 1e-6))
            score += idf * (tf[term] * (k1 + 1.0) / max(denom, 1e-6))
        scores.append(float(score))
    return scores


def _embedding_scores(query: str, docs: List[str]) -> List[float]:
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
    except Exception as exc:
        raise RuntimeError("retriever=embedding requires scikit-learn in this lightweight implementation") from exc
    if not docs:
        return []
    matrix = TfidfVectorizer().fit_transform([query] + docs)
    sims = cosine_similarity(matrix[0:1], matrix[1:]).reshape(-1)
    return [float(x) for x in sims]


def retrieve_history(sample: dict, task: str, k: int, retriever: str = "bm25", cfg: dict | None = None) -> List[dict]:
    cfg = cfg or {}
    rows = [{"index": i, "id": history_id(sample, item, i), "item": item} for i, item in enumerate(sample.get("profile", []) or [])]
    if not rows or k <= 0:
        return []
    query = query_text_for_task(task, sample)
    docs = [history_input_text(r["item"]) for r in rows]
    retriever = str(retriever or "bm25").lower()
    if retriever == "bm25":
        scores = _bm25_scores(query, docs)
    elif retriever == "embedding":
        scores = _embedding_scores(query, docs)
    else:
        raise ValueError(f"Unknown retriever: {retriever}")
    for row, score in zip(rows, scores):
        row["score"] = round(float(score), 6)
    rows.sort(key=lambda r: (r.get("score", 0.0), -r["index"]), reverse=True)
    return rows[: int(k)]


def build_rag_prompt(sample: dict, task: str, cfg: dict) -> dict:
    k = int(cfg.get("rag_k", 5) or 5)
    retriever = str(cfg.get("retriever", "bm25")).lower()
    selected = retrieve_history(sample, task, k=k, retriever=retriever, cfg=cfg)
    max_history_tokens = cfg.get("max_history_tokens")
    history_text = render_history(task, sample, selected, cfg=cfg, max_tokens=max_history_tokens)
    return {
        "prompt": build_instruction_prompt(task, sample, cfg, history_text=history_text),
        "selected_history_ids": [r["id"] for r in selected],
        "retrieved_history_ids": [r["id"] for r in selected],
        "history_candidate_ids": [history_id(sample, item, i) for i, item in enumerate(sample.get("profile", []) or [])],
        "requested_k": k,
        "actual_selected_k": len(selected),
        "retrieval_scores": [r.get("score", 0.0) for r in selected],
        "query": query_text_for_task(task, sample),
        "history_text": history_text,
        "profile": "",
        "profile_prompt": "",
        "history_source": f"rag_{retriever}",
    }

"""User embedding construction for PER-PCS, MTA, and PROPER."""
from __future__ import annotations

import hashlib
import os
from typing import Dict, Iterable, List, Mapping, Sequence

from src.personalized_ai.train_utils import group_samples_by_user
from src.utils.io import ensure_dir, write_json


def _history_texts(samples: Sequence[Mapping]) -> List[str]:
    texts = []
    seen = set()
    for sample in samples:
        for item in sample.get("profile") or []:
            if not isinstance(item, Mapping):
                continue
            key = item.get("id") or (item.get("text"), item.get("input"))
            if key in seen:
                continue
            seen.add(key)
            parts = [
                str(item.get("input", item.get("text", ""))),
                str(item.get("output", item.get("category", item.get("score", item.get("title", ""))))),
            ]
            text = " ".join(p for p in parts if p).strip()
            if text:
                texts.append(text)
    return texts


def _hash_embedding(text: str, dim: int = 384) -> List[float]:
    vals = [0.0] * dim
    tokens = text.lower().split()
    for token in tokens:
        h = hashlib.sha256(token.encode("utf-8")).digest()
        idx = int.from_bytes(h[:4], "little") % dim
        sign = 1.0 if h[4] % 2 == 0 else -1.0
        vals[idx] += sign
    norm = sum(v * v for v in vals) ** 0.5 or 1.0
    return [v / norm for v in vals]


def _mean(vectors: Sequence[Sequence[float]]) -> List[float]:
    if not vectors:
        return []
    dim = len(vectors[0])
    out = [0.0] * dim
    for vec in vectors:
        for i, val in enumerate(vec):
            out[i] += float(val)
    return [v / len(vectors) for v in out]


def build_user_embeddings(samples: Sequence[dict], cfg: Mapping, out_dir: str, prefix_len: int = 2) -> dict:
    """Build and save one embedding per inferred user.

    Strict mode uses an encoder-only LM such as DeBERTa-v3-large. If it cannot
    be loaded, the configured sentence-transformer fallback is tried and marked
    as approximation. A deterministic hash encoder is the last sanity fallback.
    """
    ensure_dir(out_dir)
    emb_cfg = cfg.get("user_embedding", cfg)
    encoder_name = emb_cfg.get("encoder_name") or emb_cfg.get("encoder") or "microsoft/deberta-v3-large"
    fallback_name = emb_cfg.get("fallback_encoder", "sentence-transformers/all-MiniLM-L6-v2")
    max_items = emb_cfg.get("max_history_items")
    grouped = group_samples_by_user(samples, prefix_len=prefix_len)
    user_texts = {u: _history_texts(rows) for u, rows in grouped.items()}
    if max_items:
        user_texts = {u: texts[: int(max_items)] for u, texts in user_texts.items()}

    embeddings: Dict[str, List[float]] = {}
    meta = {
        "encoder_name": encoder_name,
        "embedding_dim": None,
        "num_users": len(grouped),
        "whether_deberta_strict": False,
        "encoder_mode": "uninitialized",
    }
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(encoder_name, local_files_only=True, trust_remote_code=True)
        model = AutoModel.from_pretrained(encoder_name, local_files_only=True, trust_remote_code=True)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        model.eval()
        with torch.no_grad():
            for user, texts in user_texts.items():
                item_vecs = []
                for text in texts or [""]:
                    enc = tokenizer(text, truncation=True, max_length=int(emb_cfg.get("max_length", 256)), return_tensors="pt").to(device)
                    out = model(**enc)
                    mask = enc.get("attention_mask").unsqueeze(-1)
                    vec = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
                    item_vecs.append(vec[0].detach().cpu())
                user_vec = torch.stack(item_vecs, dim=0).mean(dim=0)
                embeddings[user] = user_vec.tolist()
        meta.update({
            "encoder_name": encoder_name,
            "embedding_dim": len(next(iter(embeddings.values()))) if embeddings else 0,
            "whether_deberta_strict": "deberta" in str(encoder_name).lower(),
            "encoder_mode": "encoder_only_lm",
        })
        torch.save(embeddings, os.path.join(out_dir, "user_embeddings.pt"))
    except Exception as strict_exc:
        try:
            from sentence_transformers import SentenceTransformer
            import torch

            model = SentenceTransformer(fallback_name)
            for user, texts in user_texts.items():
                item_vectors = model.encode(texts or [""], convert_to_numpy=True, normalize_embeddings=True)
                embeddings[user] = item_vectors.mean(axis=0).tolist()
            meta.update({
                "encoder_name": fallback_name,
                "embedding_dim": len(next(iter(embeddings.values()))) if embeddings else 0,
                "whether_deberta_strict": False,
                "encoder_mode": "sentence_transformer_approx",
                "strict_encoder_error": str(strict_exc),
            })
            torch.save(embeddings, os.path.join(out_dir, "user_embeddings.pt"))
        except Exception as fallback_exc:
            import torch

            dim = int(emb_cfg.get("hash_dim", 384))
            for user, texts in user_texts.items():
                item_vecs = [_hash_embedding(text, dim=dim) for text in texts or [""]]
                embeddings[user] = _mean(item_vecs)
            meta.update({
                "encoder_name": "deterministic_hash_encoder",
                "embedding_dim": dim,
                "whether_deberta_strict": False,
                "encoder_mode": "hash_approx",
                "strict_encoder_error": str(strict_exc),
                "fallback_encoder_error": str(fallback_exc),
            })
            torch.save(embeddings, os.path.join(out_dir, "user_embeddings.pt"))
    write_json(os.path.join(out_dir, "user_embedding_meta.json"), meta)
    return {"embeddings": embeddings, "meta": meta}


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    num = sum(float(x) * float(y) for x, y in zip(a, b))
    da = sum(float(x) * float(x) for x in a) ** 0.5
    db = sum(float(y) * float(y) for y in b) ** 0.5
    return num / (da * db) if da and db else 0.0


def select_most_active_by_kmeans(
    embeddings: Mapping[str, Sequence[float]],
    history_counts: Mapping[str, int],
    k: int,
) -> List[str]:
    users = list(embeddings.keys())
    if not users:
        return []
    k = min(int(k), len(users))
    try:
        from sklearn.cluster import KMeans

        X = [embeddings[u] for u in users]
        labels = KMeans(n_clusters=k, random_state=42, n_init="auto").fit_predict(X)
        selected = []
        for label in range(k):
            cluster_users = [u for u, lab in zip(users, labels) if int(lab) == label]
            if cluster_users:
                selected.append(sorted(cluster_users, key=lambda u: (-int(history_counts.get(u, 0)), u))[0])
        return selected
    except Exception:
        return sorted(users, key=lambda u: (-int(history_counts.get(u, 0)), u))[:k]

"""Read-only validation for frozen Stage B logical-unit artifacts.

This module deliberately does not construct prompts, retrieve history, generate
profiles, or load a model. The strict runner can consume only validated artifacts.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping


PRIMARY_METHODS = ("no_profile", "icl_recent", "rag", "proper_style_pag")
PRIMARY_POLICIES = (
    "full_kv_strict_backend",
    "streamingllm_strict_candidate",
    "h2o_strict_candidate",
)


class ArtifactContractError(ValueError):
    """Raised when frozen prompt/token artifacts do not form a paired unit."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> Iterable[dict]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def validate_logical_unit(row: Mapping[str, object]) -> dict:
    method = str(row.get("method", ""))
    if method not in PRIMARY_METHODS:
        raise ArtifactContractError(f"unsupported Stage B prompt method: {method}")
    conditions = list(row.get("planned_conditions") or [])
    if conditions and tuple(conditions) != PRIMARY_POLICIES:
        raise ArtifactContractError("logical unit must freeze strict-full, StreamingLLM, and H2O exactly once")
    for field in ("task", "sample_id", "prompt_text_sha256", "token_ids_sha256", "generation_config_sha256"):
        if not row.get(field):
            raise ArtifactContractError(f"logical unit is missing {field}")
    return {
        "logical_unit_id": row.get("logical_unit_id"),
        "task": row["task"],
        "method": method,
        "sample_id": str(row["sample_id"]),
        "prompt_text_sha256": row["prompt_text_sha256"],
        "token_ids_sha256": row["token_ids_sha256"],
        "generation_config_sha256": row["generation_config_sha256"],
        "planned_conditions": conditions or list(PRIMARY_POLICIES),
    }


def load_validated_logical_units(path: Path) -> list[dict]:
    rows = [validate_logical_unit(row) for row in read_jsonl(path)]
    keys = [(row["task"], row["method"], row["sample_id"]) for row in rows]
    if len(keys) != len(set(keys)):
        raise ArtifactContractError("duplicate Stage B logical-unit key")
    return rows

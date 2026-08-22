"""Durable, isolated artifacts for Stage B proper-style profile generation.

The functions here deliberately operate outside the frozen profile cache.  A
successful generation is committed as an immutable per-unit directory, so a
later reviewed promotion can never overwrite an old baseline cache row.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from src.prompt_baselines.prompt_templates import clean_text


SCHEMA_VERSION = 1
PROFILE_ARTIFACT_FORMAT_VERSION = 1
PRIMARY_TASKS = ("LaMP-1", "LaMP-2", "LaMP-3", "LaMP-5", "LaMP-7")


class ProfileArtifactError(RuntimeError):
    """Raised when an immutable profile artifact contract is violated."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), default=str)


def sha_obj(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def sha_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def atomic_write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True, default=str) + "\n")


def write_jsonl(path: Path, values: Iterable[Mapping[str, Any]]) -> None:
    payload = "".join(canonical(value) + "\n" for value in values)
    atomic_write_text(path, payload)


def file_or_text_hash(path: Path) -> str:
    return sha_file(path) if path.is_file() else ""


def unit_slug(generation_unit_id: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", generation_unit_id).strip("._")
    return safe[:96] + "__" + sha_text(generation_unit_id)[:16]


def _under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def reject_formal_cache_root(path: Path, repo_root: Path) -> None:
    cache_root = (repo_root / "outputs" / "profile_cache_proper_style_pag_v2").resolve()
    if _under(path, cache_root):
        raise ProfileArtifactError("profile artifact output must not write to the frozen proper-style cache")


def profile_unit_paths(output_root: Path, generation_unit_id: str) -> dict[str, Path]:
    root = output_root.resolve() / "artifacts" / unit_slug(generation_unit_id)
    return {
        "root": root,
        "raw": root / "raw_generation.txt",
        "normalized": root / "normalized_profile.txt",
        "metadata": root / "metadata.json",
        "completion": root / "completion.json",
    }


def validate_unit_schema(unit: Mapping[str, Any]) -> None:
    required = (
        "generation_unit_id", "task", "user_id", "profile_cache_key",
        "source_history_sha256", "profile_prompt_text_path",
        "profile_prompt_text_sha256", "profile_prompt_token_ids_sha256",
        "profile_model", "profile_model_revision", "tokenizer",
        "chat_template_sha256", "generation_config_sha256", "resume_key",
    )
    missing = [name for name in required if unit.get(name) in (None, "", [])]
    if missing:
        raise ProfileArtifactError(f"generation unit is missing required fields: {missing}")
    if str(unit["task"]) not in PRIMARY_TASKS:
        raise ProfileArtifactError(f"generation unit uses non-primary task {unit['task']!r}")
    expected_key = f"{unit['task']}:{unit['user_id']}"
    if str(unit["profile_cache_key"]) != expected_key:
        raise ProfileArtifactError("profile cache key does not use the frozen task + user_id schema")
    if str(unit["resume_key"]) != expected_key:
        raise ProfileArtifactError("resume key does not equal the frozen task + user_id key")


def validate_unit_prompt(unit: Mapping[str, Any]) -> str:
    validate_unit_schema(unit)
    path = Path(str(unit["profile_prompt_text_path"]))
    if not path.is_file():
        raise ProfileArtifactError(f"profile prompt text is absent: {path}")
    prompt = path.read_text(encoding="utf-8")
    if sha_text(prompt) != str(unit["profile_prompt_text_sha256"]):
        raise ProfileArtifactError("profile prompt text SHA256 mismatch")
    return prompt


def rendered_chat_prompt(tokenizer: Any, prompt: str) -> str:
    """Exactly mirrors ``HFLMWrapper._encode_prompt`` before tensor conversion."""
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
    except Exception:
        return prompt


def tokenize_profile_prompt(tokenizer: Any, prompt: str) -> tuple[list[int], str]:
    rendered = rendered_chat_prompt(tokenizer, prompt)
    encoded = tokenizer(rendered, add_special_tokens=True)
    token_ids = [int(value) for value in encoded["input_ids"]]
    return token_ids, rendered


def generated_profile_validation(raw_generation: str, profile_prompt: str) -> dict[str, Any]:
    normalized = clean_text(raw_generation)
    raw = "" if raw_generation is None else str(raw_generation)
    lower = normalized.lower()
    reasons: list[str] = []
    if not raw.strip():
        reasons.append("INVALID_EMPTY")
    if profile_prompt and profile_prompt in raw:
        reasons.append("INVALID_PROMPT_ECHO")
    system_error_markers = (
        "as an ai language model",
        "i'm sorry, but i cannot",
        "i cannot fulfill",
        "traceback (most recent call last)",
    )
    if any(marker in lower for marker in system_error_markers):
        reasons.append("INVALID_SYSTEM_ERROR")
    if any(ord(char) < 32 and char not in "\n\r\t" for char in raw):
        reasons.append("INVALID_OTHER_FROZEN_RULE")
    return {
        "validation_status": "VALID" if not reasons else reasons[0],
        "validation_reasons": reasons,
        "normalized_profile": normalized,
        "raw_generation_sha256": sha_text(raw),
        "normalized_profile_sha256": sha_text(normalized),
    }


def completion_is_valid(unit: Mapping[str, Any], output_root: Path) -> bool:
    paths = profile_unit_paths(output_root, str(unit["generation_unit_id"]))
    if not all(paths[name].is_file() for name in ("raw", "normalized", "metadata", "completion")):
        return False
    try:
        metadata = read_json(paths["metadata"])
        completion = read_json(paths["completion"])
    except Exception:
        return False
    if metadata.get("generation_unit_id") != unit.get("generation_unit_id"):
        return False
    if metadata.get("profile_cache_key") != unit.get("profile_cache_key"):
        return False
    if metadata.get("source_history_sha256") != unit.get("source_history_sha256"):
        return False
    if metadata.get("profile_prompt_text_sha256") != unit.get("profile_prompt_text_sha256"):
        return False
    if metadata.get("validation_status") != "VALID":
        return False
    if sha_file(paths["raw"]) != metadata.get("raw_generation_file_sha256"):
        return False
    if sha_file(paths["normalized"]) != metadata.get("normalized_profile_file_sha256"):
        return False
    return completion.get("status") == "COMPLETED"


def staged_commit_profile(
    output_root: Path,
    unit: Mapping[str, Any],
    raw_generation: str,
    validation: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> dict[str, Path]:
    """Commit all profile files atomically at directory granularity.

    Existing final artifacts are never replaced.  An interrupted staging
    directory is intentionally retained for diagnosis while a later attempt
    uses a new staging name.
    """
    paths = profile_unit_paths(output_root, str(unit["generation_unit_id"]))
    if paths["root"].exists():
        if completion_is_valid(unit, output_root):
            return paths
        raise ProfileArtifactError("conflicting or partial final profile artifact exists; refusing overwrite")
    staging_parent = output_root.resolve() / ".staging" / unit_slug(str(unit["generation_unit_id"]))
    staging_parent.mkdir(parents=True, exist_ok=True)
    stage = staging_parent / f"attempt_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')}_{os.getpid()}"
    stage.mkdir(parents=True, exist_ok=False)
    raw_path = stage / "raw_generation.txt"
    normalized_path = stage / "normalized_profile.txt"
    atomic_write_text(raw_path, str(raw_generation))
    atomic_write_text(normalized_path, str(validation["normalized_profile"]))
    payload = dict(metadata)
    payload.update({
        "raw_generation_file_sha256": sha_file(raw_path),
        "normalized_profile_file_sha256": sha_file(normalized_path),
    })
    atomic_write_json(stage / "metadata.json", payload)
    atomic_write_json(stage / "completion.json", {
        "schema_version": SCHEMA_VERSION,
        "artifact_format_version": PROFILE_ARTIFACT_FORMAT_VERSION,
        "status": "COMPLETED",
        "generation_unit_id": unit["generation_unit_id"],
        "completed_at": utc_now(),
        "metadata_sha256": sha_file(stage / "metadata.json"),
        "raw_generation_file_sha256": payload["raw_generation_file_sha256"],
        "normalized_profile_file_sha256": payload["normalized_profile_file_sha256"],
    })
    paths["root"].parent.mkdir(parents=True, exist_ok=True)
    os.replace(stage, paths["root"])
    return paths


def base_generation_metadata(
    unit: Mapping[str, Any],
    profile_prompt_token_count: int,
    profile_prompt_token_ids_sha256: str,
    raw_generation: str,
    validation: Mapping[str, Any],
    stats: Mapping[str, Any],
    started_at: str,
    finished_at: str,
    git_commit: str,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_format_version": PROFILE_ARTIFACT_FORMAT_VERSION,
        "generation_unit_id": unit["generation_unit_id"],
        "task": unit["task"],
        "user_id": unit["user_id"],
        "profile_cache_key": unit["profile_cache_key"],
        "source_history_sha256": unit["source_history_sha256"],
        "profile_prompt_text_sha256": unit["profile_prompt_text_sha256"],
        "profile_prompt_token_ids_sha256": profile_prompt_token_ids_sha256,
        "profile_prompt_token_count": profile_prompt_token_count,
        "profile_model": unit["profile_model"],
        "profile_model_revision": unit["profile_model_revision"],
        "tokenizer": unit["tokenizer"],
        "tokenizer_revision": unit.get("tokenizer_revision"),
        "chat_template_sha256": unit["chat_template_sha256"],
        "generation_config_sha256": unit["generation_config_sha256"],
        "random_seed": unit.get("random_seed"),
        "raw_generation_sha256": sha_text(raw_generation),
        "normalized_profile_sha256": validation["normalized_profile_sha256"],
        "normalization_config_sha256": unit.get("normalization_config_sha256"),
        "validation_config_sha256": unit.get("validation_config_sha256"),
        "validation_status": validation["validation_status"],
        "validation_reasons": validation["validation_reasons"],
        "generation_started_at": started_at,
        "generation_finished_at": finished_at,
        "runtime_seconds": stats.get("latency"),
        "input_tokens": stats.get("original_prompt_kv_len", profile_prompt_token_count),
        "output_tokens": stats.get("generated_tokens"),
        "device": stats.get("device"),
        "dtype": stats.get("dtype"),
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "runner_version": "stage_b2_profile_generation_runner_v1",
        "git_commit": git_commit,
    }

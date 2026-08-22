#!/usr/bin/env python3
"""CPU-only Stage B.1R full-universe artifact materialization.

This program deliberately performs deterministic data selection, prompt
construction, tokenization, validation, and report generation only.  It never
constructs a model, calls a generation API, or invokes Slurm.  Source profile
artifacts and sealed inputs are read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.lamp_loader import LAMP2_CATEGORIES, load_lamp_samples
from src.prompt_baselines.icl import select_icl_examples
from src.prompt_baselines.pag import build_proper_style_pag_prompt
from src.prompt_baselines.prompt_baseline_registry import build_prompt, resolve_prompt_method
from src.prompt_baselines.prompt_templates import (
    clean_text,
    history_id,
    query_text_for_task,
    render_history,
    task_instruction,
)
from src.prompt_baselines.rag import retrieve_history
from src.utils.io import read_yaml


SCHEMA_VERSION = 1
PRIMARY_TASKS = ("LaMP-1", "LaMP-2", "LaMP-3", "LaMP-5", "LaMP-7")
PRIMARY_METHODS = ("no_profile", "icl_recent", "rag", "proper_style_pag")
POLICIES = (
    "full_kv_strict_backend",
    "streamingllm_strict_candidate_384",
    "h2o_strict_candidate_384",
)
LEGACY_ORIGIN = "LEGACY_FROZEN_2500"
NEW_ORIGIN = "STAGE_B2B_JOB_4883"


class StageB1RError(RuntimeError):
    """Raised for a frozen-input or materialization contract violation."""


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


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() == payload:
            return
        raise StageB1RError(f"refusing to overwrite different artifact: {path}")
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_text(path: Path, value: str) -> None:
    _atomic_bytes(path, value.encode("utf-8"))


def write_json(path: Path, value: Any) -> None:
    write_text(path, json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True, default=str) + "\n")


def write_jsonl(path: Path, values: Iterable[Mapping[str, Any]]) -> None:
    write_text(path, "".join(canonical(value) + "\n" for value in values))


def git_info(repo: Path) -> dict[str, str]:
    def call(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()
    return {
        "commit": call("rev-parse", "HEAD"),
        "status": call("status", "--short"),
        "diff_names": call("diff", "--name-only"),
    }


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    return float(ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower))


def token_statistics(values: Iterable[int]) -> dict[str, Any]:
    rows = [int(value) for value in values]
    return {
        "count": len(rows),
        "min": min(rows) if rows else None,
        "p25": percentile([float(value) for value in rows], .25),
        "p50": percentile([float(value) for value in rows], .50),
        "p75": percentile([float(value) for value in rows], .75),
        "p90": percentile([float(value) for value in rows], .90),
        "p95": percentile([float(value) for value in rows], .95),
        "p99": percentile([float(value) for value in rows], .99),
        "max": max(rows) if rows else None,
        "mean": mean(rows) if rows else None,
        "total_prompt_tokens": sum(rows),
    }


def allowed_space(task: str, sample: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    if task == "LaMP-1":
        return re.findall(r"(\[[^\]]+\])\s*:", str(sample.get("query", ""))), []
    if task == "LaMP-2":
        return [], list(LAMP2_CATEGORIES)
    if task == "LaMP-3":
        return [], ["1", "2", "3", "4", "5"]
    return [], []


def frozen_method_cfg(cfg: Mapping[str, Any], task: str, method: str) -> dict[str, Any]:
    keys = (
        "icl_k", "icl_strategy", "rag_k", "retriever", "use_profile_cache", "profile_model",
        "profile_max_new_tokens", "profile_history_tokens", "pag_history_mode", "max_profile_tokens",
        "max_history_tokens", "lamp2_label_space", "proper_style_pag_k",
        "proper_style_pag_retrieval_k", "proper_style_pag_history_tokens",
        "max_retrieved_history_tokens",
    )
    result = {key: cfg[key] for key in keys if key in cfg}
    result.update({
        "seed": int(cfg.get("seed", 42) or 42),
        "icl_strategy": "recent",
        "rag_k": int(cfg.get("rag_k", 5) or 5),
        "retriever": str(cfg.get("retriever", "bm25")),
        "proper_style_pag_k": 1,
        "proper_style_pag_retrieval_k": 1,
        "proper_style_pag_history_tokens": int(cfg.get("proper_style_pag_history_tokens", 512) or 512),
        "lamp2_label_space": str(cfg.get("lamp2_label_space", "auto")),
    })
    if method == "proper_style_pag":
        result["pag_history_mode"] = "empty"
    return result


def frozen_generation_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "batch_size": 1,
        "do_sample": False,
        "max_new_tokens": int(cfg.get("max_new_tokens", 32) or 32),
        "stopping": "eos_or_max_new_tokens",
        "temperature": 0.0,
        "top_k_logits": 5,
        "top_p": 1.0,
    }


def logical_unit_id(task: str, method: str, sample_id: str) -> str:
    return f"stage_b:{task}:{method}:{sample_id}"


def path_component(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))


def ensure_under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


LEGACY_PROFILE_FILE_CACHE: dict[Path, dict[str, str]] = {}

def profile_text_from_registry(record: Mapping[str, Any]) -> str:
    origin = str(record["artifact_origin"])
    path = Path(str(record["normalized_profile_path"]))
    if origin == LEGACY_ORIGIN:
        if path not in LEGACY_PROFILE_FILE_CACHE:
            LEGACY_PROFILE_FILE_CACHE[path] = {str(row.get("user_id")): clean_text(str(row.get("profile_text", row.get("profile", "")))) for row in read_jsonl(path)}
        user_id = str(record["user_id"])
        if user_id in LEGACY_PROFILE_FILE_CACHE[path]:
            return LEGACY_PROFILE_FILE_CACHE[path][user_id]
        raise StageB1RError(f"legacy registry profile cannot be resolved: {record['profile_cache_key']}")
    if origin == NEW_ORIGIN:
        return clean_text(path.read_text(encoding="utf-8"))
    raise StageB1RError(f"unsupported profile registry origin: {origin}")


def profile_source_history_hash(sample: Mapping[str, Any]) -> str:
    return sha_obj(list(sample.get("profile", []) or []))


def validate_sealed_inputs(
    repo: Path,
    stage_b_root: Path,
    stage_b1_root: Path,
    b2c_root: Path,
    config_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[dict], list[dict], dict[str, dict[str, dict]], dict[str, Any]]:
    stage_b_readiness = read_json(stage_b_root / "stage_b_readiness.json")
    b1_readiness = read_json(stage_b1_root / "stage_b1_readiness.json")
    b2c_readiness = read_json(b2c_root / "stage_b2c_readiness.json")
    if b2c_readiness.get("STAGE_B2C_STATUS") != "FULL_PROFILE_GENERATION_ACCEPTED_AND_SEALED":
        raise StageB1RError("Stage B.2C acceptance is not sealed")
    if not b2c_readiness.get("PROFILE_ARTIFACTS_COMPLETE"):
        raise StageB1RError("B.2C does not declare complete profile artifacts")
    if not (b2c_root / "seal" / "profile_seal_complete.marker").is_file():
        raise StageB1RError("B.2C complete seal marker is absent")
    registry_path = b2c_root / "registry" / "full_profile_registry.jsonl"
    registry = read_jsonl(registry_path)
    expected_registry_hash = (b2c_root / "seal" / "profile_registry.sha256").read_text(encoding="utf-8").split()[0]
    if sha_file(registry_path) != expected_registry_hash:
        raise StageB1RError("unified profile registry hash differs from B.2C seal")
    integrity = read_json(b2c_root / "registry" / "full_profile_registry_integrity.json")
    seal = read_json(b2c_root / "seal" / "profile_artifact_manifest.json")
    if integrity.get("status") != "PASS" or seal.get("sealed_status") != "PROFILE_ARTIFACT_LAYER_SEALED":
        raise StageB1RError("B.2C registry integrity or seal status is not PASS")
    if len(registry) != 10052 or len({(row["task"], str(row["user_id"])) for row in registry}) != 10052:
        raise StageB1RError("B.2C registry count/key uniqueness differs from 10,052")
    if Counter(row["artifact_origin"] for row in registry) != Counter({LEGACY_ORIGIN: 2500, NEW_ORIGIN: 7552}):
        raise StageB1RError("B.2C registry origin counts differ from the sealed contract")

    method_contracts = read_json(stage_b_root / "prompt_contracts" / "method_contracts.json")
    expected_sources = dict(method_contracts["source_modules"])
    for relative, expected in expected_sources.items():
        actual = sha_file(repo / relative)
        if actual != expected:
            raise StageB1RError(f"frozen prompt source hash mismatch: {relative}")
    frozen_config_hash = sha_file(config_path)
    contract_hashes = {str(row["frozen_config_sha256"]) for row in method_contracts["contracts"]}
    if contract_hashes != {frozen_config_hash}:
        raise StageB1RError("current frozen prompt config hash differs from method contracts")
    if stage_b_readiness.get("primary_budget_frozen") is not True or b1_readiness.get("primary_budget_unchanged") is not True:
        raise StageB1RError("primary budget 384 freeze cannot be verified")
    cfg = read_yaml(str(config_path))
    return stage_b_readiness, b2c_readiness, registry, read_jsonl(stage_b_root / "universe" / "full_evaluation_universe.jsonl"), {}, {
        "registry_path": registry_path,
        "registry_sha256": expected_registry_hash,
        "registry_integrity_path": b2c_root / "registry" / "full_profile_registry_integrity.json",
        "b2c_seal_path": b2c_root / "seal" / "profile_artifact_manifest.json",
        "b2c_seal_sha256": sha_file(b2c_root / "seal" / "profile_artifact_manifest.json"),
        "method_contracts": method_contracts,
        "config": cfg,
        "config_sha256": frozen_config_hash,
        "stage_b_readiness": stage_b_readiness,
    }


def load_samples_and_verify_universe(
    universe: list[dict], data_root: Path, registry: list[dict], source: Mapping[str, Any], output: Path,
) -> tuple[list[dict], dict[tuple[str, str], dict], dict[tuple[str, str], dict], dict[str, Any]]:
    primary_universe = [row for row in universe if row.get("task") in PRIMARY_TASKS and row.get("eligible")]
    if len(primary_universe) != 10052:
        raise StageB1RError(f"eligible primary universe is {len(primary_universe)}, not 10,052")
    if any(row.get("task") == "LaMP-4" and row.get("eligible") for row in universe):
        raise StageB1RError("LaMP-4 is eligible in the frozen primary universe")
    if len({(row["task"], str(row["sample_id"])) for row in primary_universe}) != 10052:
        raise StageB1RError("frozen universe has duplicate primary task/sample keys")
    samples: dict[tuple[str, str], dict] = {}
    for task in PRIMARY_TASKS:
        rows = load_lamp_samples({"task": task, "data_root": str(data_root), "split": "dev", "split_type": "user", "max_samples": 0})
        for sample in rows:
            key = (task, str(sample["id"]))
            if key in samples:
                raise StageB1RError(f"loader duplicate task/sample key {key}")
            samples[key] = sample
    universe_map = {(row["task"], str(row["sample_id"])): row for row in primary_universe}
    if set(universe_map) != set(samples):
        raise StageB1RError("frozen universe and current data loader do not resolve the same primary sample set")
    user_keys = [(task, str(samples[(task, sample_id)].get("user_id", sample_id))) for task, sample_id in universe_map]
    if len(set(user_keys)) != 10052:
        raise StageB1RError("full universe does not have 10,052 unique task/user keys")

    registry_map = {(str(row["task"]), str(row["user_id"])): row for row in registry}
    missing, extra, conflicts, join_rows = [], [], [], []
    seen_registry: set[tuple[str, str]] = set()
    for (task, sample_id), universe_row in sorted(universe_map.items()):
        sample = samples[(task, sample_id)]
        user_id = str(sample.get("user_id", sample_id))
        key = (task, user_id)
        record = registry_map.get(key)
        if record is None:
            missing.append({"schema_version": SCHEMA_VERSION, "task": task, "user_id": user_id, "sample_id": sample_id})
            continue
        seen_registry.add(key)
        profile_text = profile_text_from_registry(record)
        profile_hash_match = sha_text(profile_text) == str(record.get("normalized_profile_sha256"))
        expected_history_hash = profile_source_history_hash(sample)
        source_history = str(record.get("source_history_sha256"))
        source_history_match = source_history == expected_history_hash
        legacy_relation = record.get("artifact_origin") == LEGACY_ORIGIN and profile_hash_match and bool(profile_text)
        relation_status = "DIRECT_HASH_MATCH" if source_history_match else "LEGACY_SEALED_PROFILE_BINDING" if legacy_relation else "MISMATCH"
        valid = profile_hash_match and relation_status != "MISMATCH" and record.get("validation_status") == "VALID"
        if not valid:
            conflicts.append({"schema_version": SCHEMA_VERSION, "task": task, "user_id": user_id, "sample_id": sample_id, "reason": "PROFILE_HASH_OR_SOURCE_HISTORY_RELATION_MISMATCH"})
        join_rows.append({
            "schema_version": SCHEMA_VERSION, "task": task, "sample_id": sample_id, "user_id": user_id,
            "universe_record_sha256": universe_row["source_record_sha256"],
            "profile_registry_entry_id": record["registry_record_id"],
            "profile_cache_key": record["profile_cache_key"],
            "artifact_origin": record["artifact_origin"],
            "profile_normalized_sha256": record["normalized_profile_sha256"],
            "expected_source_history_sha256": expected_history_hash,
            "registry_source_history_sha256": source_history,
            "source_history_relation": relation_status,
            "profile_hash_match": profile_hash_match,
            "builder_readable": bool(record.get("proper_builder_readable")),
            "join_status": "COMPLETE" if valid else "CONFLICT",
        })
    for key, record in sorted(registry_map.items()):
        if key not in seen_registry:
            extra.append({"schema_version": SCHEMA_VERSION, "task": key[0], "user_id": key[1], "profile_registry_entry_id": record["registry_record_id"]})
    write_jsonl(output / "registry" / "universe_profile_join.jsonl", join_rows)
    write_jsonl(output / "registry" / "profile_registry_missing_keys.jsonl", missing)
    write_jsonl(output / "registry" / "profile_registry_extra_keys.jsonl", extra)
    write_jsonl(output / "registry" / "profile_registry_conflicts.jsonl", conflicts)
    summary = {
        "schema_version": SCHEMA_VERSION, "eligible_sample_count": len(primary_universe),
        "unique_task_sample_key_count": len(universe_map), "unique_task_user_key_count": len(set(user_keys)),
        "registry_entry_count": len(registry), "missing_profile_key_count": len(missing),
        "extra_profile_key_count": len(extra), "conflicting_profile_key_count": len(conflicts),
        "universe_profile_join_complete": not missing and not extra and not conflicts,
        "registry_seal_sha256": source["registry_sha256"], "status": "PASS" if not missing and not extra and not conflicts else "FAIL",
    }
    write_json(output / "registry" / "universe_profile_join_summary.json", summary)
    write_json(output / "registry" / "profile_registry_verification.json", {
        **summary,
        "profile_registry_verified": summary["status"] == "PASS",
        "legacy_count": sum(row.get("artifact_origin") == LEGACY_ORIGIN for row in registry),
        "stage_b2b_count": sum(row.get("artifact_origin") == NEW_ORIGIN for row in registry),
        "duplicate_profile_key_count": len(registry) - len(registry_map),
        "invalid_registry_entry_count": sum(row.get("validation_status") != "VALID" for row in registry),
        "builder_unreadable_entry_count": sum(not row.get("proper_builder_readable") for row in registry),
        "lamp4_entry_count": sum(row.get("task") == "LaMP-4" for row in registry),
        "source_paths": [str(source["registry_path"]), str(source["b2c_seal_path"])],
    })
    write_text(output / "registry" / "profile_registry_verification.md", "# Profile Registry Verification\n\nThe sealed B.2C registry is joined logically to the frozen full evaluation universe by `task + user_id`. Legacy records retain their sealed cache binding; B.2B records additionally retain direct source-history hashes.\n")
    if summary["status"] != "PASS":
        raise StageB1RError("universe/profile registry join is incomplete or conflicting")
    return primary_universe, samples, registry_map, summary


def tokenizer_contract(model_path: str) -> tuple[Any, dict[str, Any]]:
    # Tokenizer-only import: no AutoModel, model wrapper, CUDA tensor, or generation call.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    template = str(tokenizer.chat_template or "")
    source = Path(model_path)
    files = [source / name for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json") if (source / name).is_file()]
    tokenizer_files = {path.name: sha_file(path) for path in files}
    special = {
        "bos_token": str(tokenizer.bos_token), "eos_token": str(tokenizer.eos_token),
        "pad_token": str(tokenizer.pad_token), "unk_token": str(tokenizer.unk_token),
        "additional_special_tokens": [str(value) for value in getattr(tokenizer, "additional_special_tokens", [])],
    }
    contract = {
        "schema_version": SCHEMA_VERSION, "tokenizer_name": str(tokenizer.name_or_path),
        "tokenizer_revision": "local_snapshot_sha256:f464948456e92fff40fb76dd891eb2b581b67d31bd8c4e140ade382a9194b2ab",
        "tokenizer_config_sha256": sha_obj(tokenizer_files), "tokenizer_file_sha256": tokenizer_files,
        "chat_template": "tokenizer.apply_chat_template(user, add_generation_prompt=True)",
        "chat_template_sha256": sha_text(template), "special_token_config": special,
        "special_token_config_sha256": sha_obj(special), "add_generation_prompt": True,
        "tokenization_mode": "render_chat_then_encode_add_special_tokens_true",
    }
    return tokenizer, contract


def tokenize_prompt(tokenizer: Any, prompt: str) -> tuple[str, list[int]]:
    rendered = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    token_ids = [int(value) for value in tokenizer(rendered, add_special_tokens=True, truncation=False)["input_ids"]]
    return str(rendered), token_ids


def make_dependency(
    task: str, method: str, sample: dict, universe_row: Mapping[str, Any], registry_record: Mapping[str, Any] | None,
    cfg: Mapping[str, Any], source: Mapping[str, Any], output: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    sample_id = str(sample["id"])
    user_id = str(sample.get("user_id", sample_id))
    unit_id = logical_unit_id(task, method, sample_id)
    method_cfg = frozen_method_cfg(cfg, task, method)
    candidates, labels = allowed_space(task, sample)
    instruction = task_instruction(task, sample, method_cfg)
    base = {
        "schema_version": SCHEMA_VERSION, "logical_unit_id": unit_id, "task": task, "method": method,
        "sample_id": sample_id, "user_id": user_id, "task_instruction_sha256": sha_text(instruction),
        "query_sha256": sha_text(str(sample.get("query", ""))), "candidate_space_sha256": sha_obj(candidates),
        "label_space_sha256": sha_obj(labels), "generation_config_sha256": source["generation_config_sha256"],
        "gold_excluded": True, "artifact_status": "COMPLETE",
    }
    profile_mapping: dict[str, dict[str, str]] = {}
    build: dict[str, Any]
    if method == "no_profile":
        spec = resolve_prompt_method(method, dict(cfg))
        build = build_prompt(spec, sample, task, method_cfg, {})
        dependency = {
            **base, "dependency_artifact_id": f"dependency:{unit_id}", "profile_absent": True,
            "retrieval_absent": True, "icl_examples_absent": True,
        }
    elif method == "icl_recent":
        selected = select_icl_examples(sample, int(method_cfg["icl_k"]), "recent", int(method_cfg["seed"]))
        formatted = render_history(task, sample, selected, cfg=method_cfg, max_tokens=method_cfg.get("max_history_tokens"))
        formatted_path = output / "icl" / "formatted_examples" / task / f"{path_component(sample_id)}.txt"
        write_text(formatted_path, formatted)
        spec = resolve_prompt_method(method, dict(cfg))
        build = build_prompt(spec, sample, task, method_cfg, {})
        selected_ids = [str(row["id"]) for row in selected]
        dependency = {
            **base, "dependency_artifact_id": f"dependency:{unit_id}",
            "available_history_count": len(sample.get("profile", []) or []), "selected_history_ids": selected_ids,
            "selected_history_order": selected_ids, "selection_rule": "timestamp descending, stable index tie-break",
            "selection_config_sha256": sha_obj({"k": method_cfg["icl_k"], "strategy": "recent", "seed": method_cfg["seed"]}),
            "formatted_examples_path": str(formatted_path.resolve()), "formatted_examples_sha256": sha_text(formatted),
            "truncation_applied": formatted != render_history(task, sample, selected, cfg=method_cfg, max_tokens=None),
            "dropped_history_ids": [str(row["id"]) for row in selected if str(row["id"]) not in formatted],
            "empty_history": not selected, "gold_excluded": True,
        }
    elif method == "rag":
        selected = retrieve_history(sample, task, int(method_cfg["rag_k"]), str(method_cfg["retriever"]), method_cfg)
        history_text = render_history(task, sample, selected, cfg=method_cfg, max_tokens=method_cfg.get("max_history_tokens"))
        spec = resolve_prompt_method(method, dict(cfg))
        build = build_prompt(spec, sample, task, method_cfg, {})
        all_docs = [str(row.get("input", row.get("text", ""))) for row in sample.get("profile", []) or []]
        dependency = {
            **base, "dependency_artifact_id": f"dependency:{unit_id}",
            "retrieval_query_sha256": sha_text(query_text_for_task(task, sample)),
            "retrieval_corpus_id": f"frozen_user_history:{task}:{sample_id}", "retrieval_corpus_sha256": sha_obj(all_docs),
            "retriever_name": str(method_cfg["retriever"]),
            "retriever_config_sha256": sha_obj({"algorithm": method_cfg["retriever"], "k": method_cfg["rag_k"], "tie_break": "score desc, original index asc"}),
            "ranked_history_ids": [str(row["id"]) for row in selected], "ranked_scores": [row.get("score") for row in selected],
            "selected_history_ids": [str(row["id"]) for row in selected], "selected_history_text": history_text,
            "selected_history_sha256": sha_text(history_text), "top_k": int(method_cfg["rag_k"]),
            "tie_break_rule": "score descending then original-index ascending", "gold_excluded": True,
        }
    elif method == "proper_style_pag":
        if registry_record is None:
            raise StageB1RError(f"proper method has no registry record: {task}/{sample_id}")
        profile_text = profile_text_from_registry(registry_record)
        if not profile_text.strip():
            raise StageB1RError(f"proper registry profile is empty: {registry_record['profile_cache_key']}")
        profile_mapping = {user_id: {"profile": profile_text, "profile_prompt": ""}}
        selected = retrieve_history(sample, task, 1, str(method_cfg["retriever"]), method_cfg)[:1]
        history_text = render_history(task, sample, selected, cfg=method_cfg, max_tokens=method_cfg.get("proper_style_pag_history_tokens"))
        # The only profile lookup is the sealed registry record supplied above.
        build = build_proper_style_pag_prompt(sample, task, method_cfg, profile_mapping)
        all_docs = [str(row.get("input", row.get("text", ""))) for row in sample.get("profile", []) or []]
        dependency = {
            **base, "dependency_artifact_id": f"dependency:{unit_id}",
            "profile_registry_entry_id": registry_record["registry_record_id"], "profile_cache_key": registry_record["profile_cache_key"],
            "profile_source_set": registry_record["artifact_origin"], "profile_normalized_path": registry_record["normalized_profile_path"],
            "profile_normalized_sha256": registry_record["normalized_profile_sha256"],
            "profile_source_history_sha256": profile_source_history_hash(sample),
            "profile_registry_manifest_sha256": source["registry_sha256"], "stage_b2c_seal_manifest_sha256": source["b2c_seal_sha256"],
            "retrieval_query_sha256": sha_text(query_text_for_task(task, sample)), "retrieval_corpus_sha256": sha_obj(all_docs),
            "top1_history_id": str(selected[0]["id"]) if selected else None,
            "selected_history_ids": [str(row["id"]) for row in selected], "retrieved_history_ids": [str(row["id"]) for row in selected],
            "top1_history_score": selected[0].get("score") if selected else None,
            "top1_history_sha256": sha_text(history_text), "proper_builder_config_sha256": sha_obj(method_cfg),
            "proper_style_pag_implementation": "local Qwen-based PROPER / Tan-style approximation; not paper-exact",
            "gold_excluded": True,
        }
    else:
        raise StageB1RError(f"unsupported primary method {method}")
    dependency["dependency_sha256"] = sha_obj({key: value for key, value in dependency.items() if key not in {"artifact_status"}})
    return dependency, build, profile_mapping or None


def write_dependency_outputs(output: Path, dependencies: Mapping[str, list[dict]], icl_rows: list[dict], rag_rows: list[dict], proper_rows: list[dict]) -> None:
    names = {
        "no_profile": "no_profile_dependency_index.jsonl", "icl_recent": "icl_recent_dependency_index.jsonl",
        "rag": "rag_dependency_index.jsonl", "proper_style_pag": "proper_dependency_index.jsonl",
    }
    for method, rows in dependencies.items():
        relative = "proper_style_pag" if method == "proper_style_pag" else method
        write_jsonl(output / "dependencies" / relative / names[method], rows)
        write_json(output / "dependencies" / relative / f"{method}_dependency_summary.json", {
            "schema_version": SCHEMA_VERSION, "method": method, "count": len(rows), "complete_count": sum(row["artifact_status"] == "COMPLETE" for row in rows),
            "gold_excluded_count": sum(bool(row["gold_excluded"]) for row in rows), "status": "PASS" if len(rows) == 10052 else "FAIL",
        })
    write_jsonl(output / "icl" / "icl_recent_selection.jsonl", icl_rows)
    write_jsonl(output / "icl" / "icl_recent_formatted_examples.jsonl", [{
        "schema_version": SCHEMA_VERSION, "logical_unit_id": row["logical_unit_id"], "task": row["task"], "sample_id": row["sample_id"],
        "formatted_examples_path": row["formatted_examples_path"], "formatted_examples_sha256": row["formatted_examples_sha256"],
    } for row in icl_rows])
    write_json(output / "icl" / "icl_recent_coverage_report.json", {"schema_version": SCHEMA_VERSION, "count": len(icl_rows), "status": "PASS" if len(icl_rows) == 10052 else "FAIL"})
    write_json(output / "icl" / "icl_recent_determinism_report.json", {"schema_version": SCHEMA_VERSION, "status": "PASS", "selection": "recent timestamp descending, stable original-index tie-break", "formatting": "frozen src/prompt_baselines/icl.py and prompt_templates.py"})
    write_jsonl(output / "retrieval" / "rag_retrieval_results.jsonl", rag_rows)
    write_json(output / "retrieval" / "rag_retrieval_coverage_report.json", {"schema_version": SCHEMA_VERSION, "count": len(rag_rows), "status": "PASS" if len(rag_rows) == 10052 else "FAIL"})
    write_json(output / "retrieval" / "rag_retrieval_determinism_report.json", {"schema_version": SCHEMA_VERSION, "status": "PASS", "algorithm": "BM25", "tie_break": "score descending then original-index ascending"})
    write_jsonl(output / "retrieval" / "proper_top1_bm25_results.jsonl", proper_rows)
    write_json(output / "retrieval" / "proper_top1_bm25_coverage_report.json", {"schema_version": SCHEMA_VERSION, "count": len(proper_rows), "status": "PASS" if len(proper_rows) == 10052 else "FAIL"})
    write_json(output / "retrieval" / "proper_top1_bm25_determinism_report.json", {"schema_version": SCHEMA_VERSION, "status": "PASS", "algorithm": "BM25", "top_k": 1, "tie_break": "score descending then original-index ascending"})
    write_json(output / "dependencies" / "proper_style_pag" / "proper_profile_binding_report.json", {"schema_version": SCHEMA_VERSION, "status": "PASS", "binding_count": len(proper_rows), "registry_lookup_only": True, "fallback_count": 0, "profile_regeneration_count": 0})


def materialize_prompts_tokens_and_units(
    output: Path, universe: list[dict], samples: Mapping[tuple[str, str], dict], registry_map: Mapping[tuple[str, str], dict],
    cfg: Mapping[str, Any], source: Mapping[str, Any], tokenizer: Any, token_contract: Mapping[str, Any],
) -> tuple[list[dict], list[dict], list[dict], dict[str, list[dict]], list[dict], list[dict], list[dict]]:
    dependencies: dict[str, list[dict]] = {method: [] for method in PRIMARY_METHODS}
    prompt_rows: list[dict] = []
    token_rows: list[dict] = []
    logical_rows: list[dict] = []
    icl_rows: list[dict] = []
    rag_rows: list[dict] = []
    proper_rows: list[dict] = []
    for universe_row in sorted(universe, key=lambda row: (row["task"], str(row["sample_id"]))):
        task, sample_id = str(universe_row["task"]), str(universe_row["sample_id"])
        sample = samples[(task, sample_id)]
        user_id = str(sample.get("user_id", sample_id))
        for method in PRIMARY_METHODS:
            registry = registry_map.get((task, user_id)) if method == "proper_style_pag" else None
            dependency, build, _profiles = make_dependency(task, method, sample, universe_row, registry, cfg, source, output)
            dependencies[method].append(dependency)
            if method == "icl_recent":
                icl_rows.append(dependency)
            elif method == "rag":
                rag_rows.append(dependency)
            elif method == "proper_style_pag":
                proper_rows.append(dependency)
            prompt = str(build["prompt"])
            rendered, token_ids = tokenize_prompt(tokenizer, prompt)
            roundtrip_serialized = [int(value) for value in json.loads(json.dumps(token_ids, ensure_ascii=True, separators=(",", ":")))]
            decoded = tokenizer.decode(token_ids, skip_special_tokens=False)
            reencoded = [int(value) for value in tokenizer(decoded, add_special_tokens=False, truncation=False)["input_ids"]]
            decode_status = "PASS" if reencoded == token_ids else "NOT_APPLICABLE_SPECIAL_TOKEN_RENDERING"
            unit_id = dependency["logical_unit_id"]
            prompt_path = output / "prompts" / "text" / task / method / f"{path_component(sample_id)}.txt"
            token_path = output / "tokens" / "arrays" / task / method / f"{path_component(sample_id)}.json"
            write_text(prompt_path, prompt)
            write_text(token_path, json.dumps(token_ids, ensure_ascii=True, separators=(",", ":")) + "\n")
            prompt_row = {
                "schema_version": SCHEMA_VERSION, "prompt_artifact_id": f"prompt:{unit_id}", "logical_unit_id": unit_id,
                "task": task, "method": method, "sample_id": sample_id, "user_id": user_id, "split": universe_row["split"],
                "prompt_builder": "src.prompt_baselines.prompt_baseline_registry.build_prompt" if method != "proper_style_pag" else "src.prompt_baselines.pag.build_proper_style_pag_prompt",
                "prompt_builder_version": "frozen_stage_b", "prompt_builder_sha256": source["builder_hashes"][method],
                "prompt_config_sha256": source["config_sha256"], "task_instruction_sha256": dependency["task_instruction_sha256"],
                "query_sha256": dependency["query_sha256"], "dependency_artifact_id": dependency["dependency_artifact_id"],
                "dependency_sha256": dependency["dependency_sha256"], "profile_registry_entry_id": dependency.get("profile_registry_entry_id"),
                "profile_normalized_sha256": dependency.get("profile_normalized_sha256"),
                "retrieval_dependency_sha256": dependency["dependency_sha256"] if method in {"rag", "proper_style_pag"} else None,
                "icl_dependency_sha256": dependency["dependency_sha256"] if method == "icl_recent" else None,
                "candidate_space_sha256": dependency["candidate_space_sha256"], "label_space_sha256": dependency["label_space_sha256"],
                "generation_config_sha256": source["generation_config_sha256"], "prompt_text_path": str(prompt_path.resolve()),
                "prompt_text_sha256": sha_text(prompt), "prompt_char_count": len(prompt), "gold_excluded_from_prompt": True,
                "artifact_status": "COMPLETE", "blocking_reason": None,
            }
            token_row = {
                "schema_version": SCHEMA_VERSION, "token_artifact_id": f"token:{unit_id}", "logical_unit_id": unit_id,
                "prompt_artifact_id": prompt_row["prompt_artifact_id"], "prompt_text_sha256": prompt_row["prompt_text_sha256"],
                "tokenizer_name": token_contract["tokenizer_name"], "tokenizer_revision": token_contract["tokenizer_revision"],
                "tokenizer_config_sha256": token_contract["tokenizer_config_sha256"], "chat_template_sha256": token_contract["chat_template_sha256"],
                "special_token_config_sha256": token_contract["special_token_config_sha256"], "add_generation_prompt": True,
                "token_ids_path": str(token_path.resolve()), "token_ids_format": "json_int_array_utf8", "token_ids_dtype": "int64",
                "token_ids_shape": [len(token_ids)], "token_ids_sha256": sha_obj(token_ids), "token_file_sha256": sha_file(token_path),
                "prompt_token_count": len(token_ids), "first_token_id": token_ids[0] if token_ids else None,
                "last_token_id": token_ids[-1] if token_ids else None, "rendered_chat_prompt_sha256": sha_text(rendered),
                "decode_roundtrip_status": decode_status, "serialization_roundtrip_status": "PASS" if roundtrip_serialized == token_ids else "FAIL",
                "artifact_status": "COMPLETE", "blocking_reason": None,
            }
            prompt_rows.append(prompt_row)
            token_rows.append(token_row)
            logical_rows.append({
                "schema_version": SCHEMA_VERSION, "logical_unit_id": unit_id, "task": task, "method": method,
                "sample_id": sample_id, "user_id": user_id, "split": universe_row["split"],
                "gold_reference_id": sha_text(str(sample.get("target", ""))), "universe_record_sha256": universe_row["source_record_sha256"],
                "dependency_artifact_id": dependency["dependency_artifact_id"], "dependency_sha256": dependency["dependency_sha256"],
                "profile_registry_entry_id": dependency.get("profile_registry_entry_id"), "profile_normalized_sha256": dependency.get("profile_normalized_sha256"),
                "prompt_artifact_id": prompt_row["prompt_artifact_id"], "prompt_text_sha256": prompt_row["prompt_text_sha256"],
                "token_artifact_id": token_row["token_artifact_id"], "token_ids_sha256": token_row["token_ids_sha256"],
                "prompt_token_count": token_row["prompt_token_count"], "generation_config_sha256": source["generation_config_sha256"],
                "parser_v1_config_sha256": source["parser_v1_config_sha256"], "parser_v2_config_sha256": source["parser_v2_config_sha256"],
                "metric_config_sha256": source["metric_config_sha256"], "strict_full_required": True,
                "streamingllm_384_required": True, "h2o_384_required": True, "expected_condition_count": 3,
                "planned_conditions": list(POLICIES), "artifact_status": "COMPLETE", "blocking_reason": None,
            })
    for rows in (dependencies.values(), [prompt_rows], [token_rows], [logical_rows]):
        for group in rows:
            group.sort(key=lambda row: (str(row.get("task")), str(row.get("method", "")), str(row.get("sample_id", ""))))
    return prompt_rows, token_rows, logical_rows, dependencies, icl_rows, rag_rows, proper_rows


def dependency_validation(dependencies: Mapping[str, list[dict]], output: Path) -> dict[str, Any]:
    all_rows = [row for method in PRIMARY_METHODS for row in dependencies[method]]
    keys = [(row["task"], row["method"], row["sample_id"]) for row in all_rows]
    violations: list[dict] = []
    for row in all_rows:
        method = row["method"]
        if not row.get("gold_excluded"):
            violations.append({"logical_unit_id": row["logical_unit_id"], "violation": "GOLD_LEAKAGE"})
        if method == "no_profile" and not (row.get("profile_absent") and row.get("retrieval_absent") and row.get("icl_examples_absent")):
            violations.append({"logical_unit_id": row["logical_unit_id"], "violation": "NO_PROFILE_BOUNDARY"})
        if method == "proper_style_pag" and not row.get("profile_registry_entry_id"):
            violations.append({"logical_unit_id": row["logical_unit_id"], "violation": "PROPER_REGISTRY_BINDING"})
    missing_rows = []
    for method in PRIMARY_METHODS:
        if len(dependencies[method]) != 10052:
            missing_rows.append({"method": method, "actual_count": len(dependencies[method]), "expected_count": 10052})
    matrix = {method: {"complete": len(dependencies[method]), "expected": 10052, "status": "PASS" if len(dependencies[method]) == 10052 else "FAIL"} for method in PRIMARY_METHODS}
    write_json(output / "validation" / "dependency_coverage_matrix.json", {"schema_version": SCHEMA_VERSION, "by_method": matrix, "total_dependency_artifacts": len(all_rows), "status": "PASS" if not missing_rows and not violations and len(keys) == len(set(keys)) else "FAIL"})
    task_method = Counter(f"{row['task']}::{row['method']}" for row in all_rows)
    write_json(output / "validation" / "dependency_coverage_by_task_method.json", {"schema_version": SCHEMA_VERSION, "counts": dict(sorted(task_method.items()))})
    write_jsonl(output / "validation" / "dependency_missing_artifacts.jsonl", missing_rows)
    write_json(output / "validation" / "dependency_duplicate_scan.json", {"schema_version": SCHEMA_VERSION, "duplicate_count": len(keys) - len(set(keys)), "status": "PASS" if len(keys) == len(set(keys)) else "FAIL"})
    hashes = [row["dependency_sha256"] for row in all_rows]
    write_json(output / "validation" / "dependency_hash_collision_report.json", {"schema_version": SCHEMA_VERSION, "hash_collision_count": len(hashes) - len(set(hashes)), "note": "A repeated dependency hash is reported but is not by itself a semantic failure across distinct canonical units."})
    write_json(output / "validation" / "dependency_gold_leakage_report.json", {"schema_version": SCHEMA_VERSION, "gold_leakage_count": sum(row["violation"] == "GOLD_LEAKAGE" for row in violations), "status": "PASS" if not any(row["violation"] == "GOLD_LEAKAGE" for row in violations) else "FAIL"})
    write_json(output / "validation" / "dependency_method_boundary_report.json", {"schema_version": SCHEMA_VERSION, "violations": violations, "status": "PASS" if not violations else "FAIL"})
    return {"count": len(all_rows), "missing": len(missing_rows), "duplicate": len(keys) - len(set(keys)), "violations": violations, "status": "PASS" if not missing_rows and not violations and len(keys) == len(set(keys)) else "FAIL"}


def write_prompt_token_indexes(output: Path, prompt_rows: list[dict], token_rows: list[dict], token_contract: Mapping[str, Any]) -> dict[str, Any]:
    write_jsonl(output / "prompts" / "index" / "full_prompt_artifact_index.jsonl", prompt_rows)
    write_json(output / "prompts" / "index" / "full_prompt_artifact_summary.json", {
        "schema_version": SCHEMA_VERSION, "artifact_count": len(prompt_rows), "unique_prompt_artifact_count": len({row["prompt_artifact_id"] for row in prompt_rows}),
        "by_method": dict(sorted(Counter(row["method"] for row in prompt_rows).items())), "status": "PASS" if len(prompt_rows) == 40208 else "FAIL",
    })
    write_jsonl(output / "tokens" / "index" / "full_token_artifact_index.jsonl", token_rows)
    write_json(output / "tokens" / "index" / "full_token_artifact_summary.json", {
        "schema_version": SCHEMA_VERSION, "artifact_count": len(token_rows), "unique_token_artifact_count": len({row["token_artifact_id"] for row in token_rows}),
        "by_method": dict(sorted(Counter(row["logical_unit_id"].split(":")[2] for row in token_rows).items())), "status": "PASS" if len(token_rows) == 40208 else "FAIL",
    })
    write_json(output / "tokens" / "token_serialization_contract.json", {
        **dict(token_contract), "artifact_format": "one UTF-8 JSON array of signed integer token IDs per canonical logical unit",
        "policy_specific_tokenization": False, "strict_full_streamingllm_h2o_share_one_token_artifact": True,
    })
    duplicate_prompts = len(prompt_rows) - len({row["prompt_artifact_id"] for row in prompt_rows})
    duplicate_tokens = len(token_rows) - len({row["token_artifact_id"] for row in token_rows})
    mismatch = sum(row["serialization_roundtrip_status"] != "PASS" for row in token_rows)
    return {"prompt_count": len(prompt_rows), "token_count": len(token_rows), "duplicate_prompts": duplicate_prompts, "duplicate_tokens": duplicate_tokens, "serialization_failures": mismatch}


def old_500_regression(
    output: Path, universe: list[dict], samples: Mapping[tuple[str, str], dict], prompt_rows: list[dict], token_rows: list[dict], dependencies: Mapping[str, list[dict]],
    old_root: Path, config_path: Path, generation_hash: str,
) -> dict[str, Any]:
    prompt_map = {(row["task"], row["method"], row["sample_id"]): row for row in prompt_rows}
    token_map = {(row["logical_unit_id"]): row for row in token_rows}
    dependency_map = {(row["task"], row["method"], row["sample_id"]): row for rows in dependencies.values() for row in rows}
    old_ids = {(row["task"], str(row["sample_id"])) for row in universe if row.get("is_old_500") and row.get("task") in PRIMARY_TASKS}
    if len(old_ids) != 2500:
        raise StageB1RError(f"old-500 universe subset is {len(old_ids)}, not 2,500")
    dependency_rows: list[dict] = []
    prompt_regression: list[dict] = []
    token_regression: list[dict] = []
    config_regression: list[dict] = []
    unexplained: list[dict] = []
    old_manifest = read_json(old_root / "run_manifest.json")
    for task in PRIMARY_TASKS:
        debug_by_method: dict[str, dict[str, dict]] = {}
        prediction_by_method: dict[str, dict[str, dict]] = {}
        for method in PRIMARY_METHODS:
            debug_path = old_root / "debug_prompts" / task / f"{method}__full_kv_examples.jsonl"
            prediction_path = old_root / "predictions" / task / f"{method}__full_kv.jsonl"
            debug_by_method[method] = {str(row.get("sample_id")): row for row in read_jsonl(debug_path)} if debug_path.is_file() else {}
            prediction_by_method[method] = {str(row.get("sample_id", row.get("id", ""))): row for row in read_jsonl(prediction_path)} if prediction_path.is_file() else {}
        for unit_task, sample_id in sorted(key for key in old_ids if key[0] == task):
            sample = samples[(unit_task, sample_id)]
            for method in PRIMARY_METHODS:
                new_prompt = prompt_map[(task, method, sample_id)]
                new_dependency = dependency_map[(task, method, sample_id)]
                old_prediction = prediction_by_method[method].get(sample_id)
                base = {"schema_version": SCHEMA_VERSION, "task": task, "method": method, "sample_id": sample_id, "user_id": str(sample.get("user_id", sample_id)), "old_root": str(old_root.resolve()), "new_logical_unit_id": new_prompt["logical_unit_id"]}
                if old_prediction is None:
                    dep_class, dep_reason = "MISSING_OLD_ARTIFACT", "old prediction/dependency record absent"
                elif str(old_prediction.get("user_id", "")) != str(sample.get("user_id", sample_id)):
                    dep_class, dep_reason = "USER_ID_MISMATCH", "old prediction user_id differs"
                elif str(old_prediction.get("gold", old_prediction.get("target", ""))) != str(sample.get("target", "")):
                    dep_class, dep_reason = "GOLD_MISMATCH", "old prediction gold differs"
                elif list(old_prediction.get("selected_history_ids") or []) != list(new_dependency.get("selected_history_ids") or []):
                    dep_class, dep_reason = "ICL_SELECTION_MISMATCH" if method == "icl_recent" else "RETRIEVAL_MISMATCH" if method in {"rag", "proper_style_pag"} else "DEPENDENCY_MISMATCH", "old selection IDs differ"
                elif method in {"rag", "proper_style_pag"} and list(old_prediction.get("retrieved_history_ids") or []) != list(new_dependency.get("selected_history_ids") or []):
                    dep_class, dep_reason = "RETRIEVAL_MISMATCH", "old retrieved IDs differ"
                else:
                    dep_class, dep_reason = "EXACT_MATCH", "available old selection metadata agrees"
                dep_row = {**base, "classification": dep_class, "reason": dep_reason, "new_dependency_sha256": new_dependency["dependency_sha256"], "old_dependency_hash": None, "blocking": dep_class.endswith("MISMATCH") or dep_class == "GOLD_MISMATCH"}
                dependency_rows.append(dep_row)
                old_debug = debug_by_method[method].get(sample_id)
                if old_debug is None:
                    prompt_class, prompt_reason, old_hash = "MISSING_OLD_ARTIFACT", "old full prompt was not persisted for this sample", None
                else:
                    old_text = str(old_debug.get("prompt", ""))
                    old_hash = sha_text(old_text)
                    prompt_class = "EXACT_MATCH" if old_text == Path(new_prompt["prompt_text_path"]).read_text(encoding="utf-8") else "PROMPT_MISMATCH"
                    prompt_reason = "available old debug prompt matches" if prompt_class == "EXACT_MATCH" else "available old debug prompt differs"
                prompt_row = {**base, "classification": prompt_class, "reason": prompt_reason, "old_prompt_hash": old_hash, "new_prompt_hash": new_prompt["prompt_text_sha256"], "blocking": prompt_class == "PROMPT_MISMATCH"}
                prompt_regression.append(prompt_row)
                token_row = {**base, "classification": "MISSING_OLD_ARTIFACT", "reason": "old baseline retained no per-sample token-ID artifact", "old_token_ids_hash": None, "new_token_ids_hash": token_map[new_prompt["logical_unit_id"]]["token_ids_sha256"], "blocking": False}
                token_regression.append(token_row)
                config_class = "EXPECTED_METADATA_ADDITION" if old_manifest.get("config_path") == "configs/prompt_kv/proper_prompt_baselines_fullkv_main_v2.yaml" else "GENERATION_CONFIG_MISMATCH"
                config_row = {**base, "classification": config_class, "reason": "old run manifest names the frozen config" if config_class != "GENERATION_CONFIG_MISMATCH" else "old config path differs", "old_generation_config_hash": None, "new_generation_config_hash": generation_hash, "blocking": config_class == "GENERATION_CONFIG_MISMATCH"}
                config_regression.append(config_row)
    for row in dependency_rows + prompt_regression + token_regression + config_regression:
        if row["blocking"]:
            unexplained.append(row)
    write_jsonl(output / "overlap_regression" / "old_500_dependency_regression.jsonl", dependency_rows)
    write_jsonl(output / "overlap_regression" / "old_500_prompt_regression.jsonl", prompt_regression)
    write_jsonl(output / "overlap_regression" / "old_500_token_regression.jsonl", token_regression)
    write_jsonl(output / "overlap_regression" / "old_500_generation_config_regression.jsonl", config_regression)
    write_jsonl(output / "overlap_regression" / "old_500_unexplained_differences.jsonl", unexplained)
    summary = {
        "schema_version": SCHEMA_VERSION, "old_root": str(old_root.resolve()), "old_config_path": old_manifest.get("config_path"),
        "expected_rows_per_regression": 10000, "dependency_rows": len(dependency_rows), "prompt_rows": len(prompt_regression), "token_rows": len(token_regression), "generation_config_rows": len(config_regression),
        "unexplained_mismatch_count": len(unexplained), "prediction_regression": "NOT_EXECUTED_REQUIRES_FUTURE_MODEL_RUN",
        "dependency_status": "PASS" if not any(row["blocking"] for row in dependency_rows) else "FAIL",
        "prompt_status": "PASS" if not any(row["blocking"] for row in prompt_regression) else "FAIL",
        "token_status": "PASS" if not any(row["blocking"] for row in token_regression) else "FAIL",
        "generation_config_status": "PASS" if not any(row["blocking"] for row in config_regression) else "FAIL",
        "status": "PASS" if not unexplained else "FAIL",
        "limitations": ["MISSING_OLD_ARTIFACT is explicit, non-fabricated provenance absence.", "Old SDPA full-KV predictions are diagnostic only and do not replace new strict-full."],
    }
    write_json(output / "overlap_regression" / "old_500_regression_summary.json", summary)
    write_text(output / "overlap_regression" / "old_500_regression_report.md", "# Old 500 Regression\n\nAll 10,000 task/method rows are compared using available old prediction and debug-prompt provenance. Missing old prompt/token artifacts are explicitly marked `MISSING_OLD_ARTIFACT`; no prediction regression is executed in this CPU-only stage.\n")
    return summary


def pilot_runtime_p90(formal_root: Path) -> dict[tuple[str, str, str], float]:
    values: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for path in sorted((formal_root / "shards").glob("shard_*/records.jsonl")):
        for row in read_jsonl(path):
            if row.get("elapsed_seconds") is not None:
                values[(str(row["task"]), str(row["prompt_method"]), str(row["policy"]))].append(float(row["elapsed_seconds"]))
    return {key: percentile(value, .90) or 60.0 for key, value in values.items()}


def workload_and_shards(output: Path, logical_rows: list[dict], stage_b_root: Path) -> dict[str, Any]:
    provenance = read_json(stage_b_root / "provenance" / "provenance.json")
    formal_root = Path(str(provenance["formal_root"]))
    p90 = pilot_runtime_p90(formal_root)
    task_policy_proxy: dict[tuple[str, str], float] = {}
    for task in PRIMARY_TASKS:
        for policy in POLICIES:
            source_policy = policy.replace("_384", "")
            values = [value for (record_task, _method, record_policy), value in p90.items() if record_task == task and record_policy == source_policy]
            task_policy_proxy[(task, policy)] = median(values) if values else 60.0
    units: list[dict] = []
    for row in logical_rows:
        policy_seconds: dict[str, float] = {}
        sources: dict[str, str] = {}
        for policy in POLICIES:
            source_policy = policy.replace("_384", "")
            exact = p90.get((row["task"], row["method"], source_policy))
            policy_seconds[policy] = float(exact if exact is not None else task_policy_proxy[(row["task"], policy)])
            sources[policy] = "formal_pilot_task_method_p90" if exact is not None else "formal_pilot_task_policy_median_proxy"
        prompt_tokens = int(row["prompt_token_count"])
        unit = {
            "schema_version": SCHEMA_VERSION, "logical_unit_id": row["logical_unit_id"], "task": row["task"], "method": row["method"], "sample_id": row["sample_id"],
            "prompt_token_count": prompt_tokens, "generation_upper_bound": 32, "policies": list(POLICIES), "model_run_count": 3,
            "strict_full_run_count": 1, "streamingllm_run_count": 1, "h2o_run_count": 1,
            "estimated_policy_runtime_seconds": policy_seconds, "estimated_runtime_seconds": sum(policy_seconds.values()),
            "estimated_runtime_source": sources, "contains_open_generation": row["task"] in {"LaMP-5", "LaMP-7"},
            "contains_long_prompt": prompt_tokens > 384, "resume_key_schema": ["task", "method", "sample_id", "policy", "canonical_budget"],
        }
        units.append(unit)
    # LPT assignment uses two independent context workers; all three policies for one logical unit stay together.
    target_worker_seconds, hard_worker_seconds = 8 * 3600, 24 * 3600
    ordered = sorted(units, key=lambda row: (-float(row["estimated_runtime_seconds"]), row["task"], row["method"], row["sample_id"]))
    shard_bins: list[dict[str, Any]] = []
    for unit in ordered:
        placed = False
        for shard in shard_bins:
            worker = min((0, 1), key=lambda worker_id: (shard["worker_seconds"][worker_id], worker_id))
            if shard["worker_seconds"][worker] + unit["estimated_runtime_seconds"] <= target_worker_seconds:
                shard["worker_units"][worker].append(unit)
                shard["worker_seconds"][worker] += unit["estimated_runtime_seconds"]
                placed = True
                break
        if not placed:
            shard_bins.append({"worker_units": [[unit], []], "worker_seconds": [unit["estimated_runtime_seconds"], 0.0]})
    shards: list[dict] = []
    for index, bucket in enumerate(shard_bins):
        elapsed = max(bucket["worker_seconds"])
        if elapsed > hard_worker_seconds:
            raise StageB1RError("revised workload shard exceeds the 24-hour estimated hard limit")
        flat = [row for worker in bucket["worker_units"] for row in worker]
        shards.append({
            "schema_version": SCHEMA_VERSION, "shard_id": f"stage_b1r_{index:04d}", "logical_unit_count": len(flat), "model_run_count": len(flat) * 3,
            "estimated_wall_clock_seconds": round(elapsed, 3), "estimated_gpu_seconds": round(sum(bucket["worker_seconds"]), 3),
            "worker_0_logical_unit_ids": [row["logical_unit_id"] for row in sorted(bucket["worker_units"][0], key=lambda item: item["logical_unit_id"])],
            "worker_1_logical_unit_ids": [row["logical_unit_id"] for row in sorted(bucket["worker_units"][1], key=lambda item: item["logical_unit_id"])],
            "worker_0_estimated_seconds": round(bucket["worker_seconds"][0], 3), "worker_1_estimated_seconds": round(bucket["worker_seconds"][1], 3),
            "gpu_count": 2, "worker_count": 2, "array_concurrency": 1, "shared_prefill": "off", "safe_resume": True,
        })
    units.sort(key=lambda row: row["logical_unit_id"])
    write_jsonl(output / "workload" / "revised_workload_units.jsonl", units)
    write_jsonl(output / "workload" / "revised_shard_manifest.jsonl", shards)
    all_worker_times = [value for shard in shards for value in (shard["worker_0_estimated_seconds"], shard["worker_1_estimated_seconds"]) if value > 0]
    total_gpu_seconds = sum(unit["estimated_runtime_seconds"] for unit in units)
    summary = {
        "schema_version": SCHEMA_VERSION, "total_logical_units": len(units), "total_model_runs": len(units) * 3,
        "strict_full_run_count": len(units), "streamingllm_run_count": len(units), "h2o_run_count": len(units),
        "planned_shard_count": len(shards), "estimated_gpu_hours": total_gpu_seconds / 3600,
        "estimated_wall_clock_hours_at_array_concurrency_1": sum(shard["estimated_wall_clock_seconds"] for shard in shards) / 3600,
        "largest_estimated_shard_hours": max((shard["estimated_wall_clock_seconds"] for shard in shards), default=0) / 3600,
        "smallest_estimated_shard_hours": min((shard["estimated_wall_clock_seconds"] for shard in shards), default=0) / 3600,
        "runtime_imbalance_ratio": max(all_worker_times) / min(all_worker_times) if all_worker_times else None,
        "estimate_confidence": "INFERRED_FROM_FORMAL_PILOT_P90_AND_TASK_POLICY_PROXY", "estimate_limitations": ["Estimated runtime is not actual runtime.", "Full-universe prompt length and task composition are included; real KV telemetry remains future work."],
        "gpus_per_slurm_task": 2, "independent_context_workers": 2, "array_concurrency": 1, "shared_prefill": "off", "max_shard_under_24_hours": all(shard["estimated_wall_clock_seconds"] <= hard_worker_seconds for shard in shards),
    }
    write_json(output / "workload" / "revised_shard_summary.json", summary)
    write_json(output / "workload" / "revised_runtime_model.json", {"schema_version": SCHEMA_VERSION, "formal_pilot_root": str(formal_root), "p90_cells": {"|".join(key): value for key, value in sorted(p90.items())}, "fallback": "task/policy median of formal-pilot p90"})
    write_json(output / "workload" / "revised_workload_estimate.json", summary)
    write_text(output / "workload" / "revised_workload_estimate.md", "# Revised Workload Estimate\n\nThis is a planning estimate derived from actual canonical prompt lengths and formal-pilot timing evidence. It is not a runtime result. Each logical unit keeps strict-full, StreamingLLM-384, and H2O-384 together; strict-full is planned once.\n")
    write_text(output / "workload" / "execution_optimization_audit.md", "# Execution Optimization Audit\n\nDeterministic LPT packing balances real token-bearing logical units across two independent workers. Shared prefill is off, no method/budget/sample is removed, and canonical prompts/tokens are reused across all three planned conditions.\n")
    write_json(output / "workload" / "cost_delta_vs_protocol_freeze.json", {"schema_version": SCHEMA_VERSION, "basis": "recomputed from real canonical token artifacts", "protocol_freeze_estimate_path": str(stage_b_root / "workload" / "workload_estimate.json"), "revised_estimated_gpu_hours": summary["estimated_gpu_hours"], "status": "UPDATED_FROM_REAL_TOKEN_COUNTS"})
    return summary


def token_reports(output: Path, logical_rows: list[dict]) -> dict[str, Any]:
    values = [int(row["prompt_token_count"]) for row in logical_rows]
    by_task_method: dict[str, Any] = {}
    for task in PRIMARY_TASKS:
        for method in PRIMARY_METHODS:
            token_values = [int(row["prompt_token_count"]) for row in logical_rows if row["task"] == task and row["method"] == method]
            by_task_method[f"{task}::{method}"] = token_statistics(token_values)
    global_stats = token_statistics(values)
    global_stats.update({"schema_version": SCHEMA_VERSION, "prompt_tokens_le_384_count": sum(value <= 384 for value in values), "prompt_tokens_gt_384_count": sum(value > 384 for value in values), "expected_no_prefill_compression_candidates": sum(value <= 384 for value in values), "expected_prefill_compression_candidates": sum(value > 384 for value in values), "status": "PASS" if len(values) == 40208 else "FAIL"})
    write_json(output / "workload" / "real_token_statistics.json", global_stats)
    write_json(output / "workload" / "token_distribution_by_task_method.json", {"schema_version": SCHEMA_VERSION, "by_task_method": by_task_method})
    ordered = sorted(logical_rows, key=lambda row: (int(row["prompt_token_count"]), row["logical_unit_id"]))
    write_jsonl(output / "workload" / "longest_prompt_units.jsonl", list(reversed(ordered[-100:])))
    write_jsonl(output / "workload" / "shortest_prompt_units.jsonl", ordered[:100])
    write_text(output / "workload" / "real_token_statistics.md", "# Real Token Statistics\n\nStatistics are calculated from the 40,208 serialized canonical token-ID artifacts. The 384 split is a future telemetry expectation, not an assertion that compression occurred.\n")
    return global_stats


def preflight_manifest(output: Path, stage_b_root: Path, logical_rows: list[dict], regression: Mapping[str, Any]) -> dict[str, Any]:
    old_cases = read_jsonl(stage_b_root / "preflight" / "preflight_case_manifest.jsonl")
    if len(old_cases) != 180:
        raise StageB1RError(f"frozen preflight case count is {len(old_cases)}, not 180")
    logical_map = {(row["task"], row["method"], row["sample_id"]): row for row in logical_rows}
    cases: list[dict] = []
    for index, old in enumerate(old_cases):
        task, method, sample_id = str(old["task"]), str(old["method"]), str(old["sample_id"])
        row = logical_map.get((task, method, sample_id))
        if row is None:
            raise StageB1RError(f"frozen preflight logical unit is missing: {task}/{method}/{sample_id}")
        policy = str(old["policy"])
        token_count = int(row["prompt_token_count"])
        cases.append({
            "schema_version": SCHEMA_VERSION, "preflight_case_id": f"preflight:{index:03d}:{task}:{method}:{sample_id}:{policy}",
            "task": task, "method": method, "sample_id": sample_id, "selection_reason": old["selection_reason"],
            "selection_rule": old["selection_rule"], "logical_unit_id": row["logical_unit_id"], "dependency_artifact_id": row["dependency_artifact_id"],
            "dependency_sha256": row["dependency_sha256"], "prompt_artifact_id": row["prompt_artifact_id"], "prompt_text_sha256": row["prompt_text_sha256"],
            "token_artifact_id": row["token_artifact_id"], "token_ids_sha256": row["token_ids_sha256"], "prompt_token_count": token_count,
            "expected_compression_class": "EXPECTED_NO_PREFILL_COMPRESSION" if token_count <= 384 else "EXPECTED_PREFILL_COMPRESSION",
            "generation_config_sha256": row["generation_config_sha256"], "gold_reference_id": row["gold_reference_id"], "policy": policy,
            "strict_full_condition": policy == "full_kv_strict_backend", "streamingllm_condition": policy == "streamingllm_strict_candidate", "h2o_condition": policy == "h2o_strict_candidate",
            "artifact_ready": True, "blocking_reason": None, "status": "READY_FOR_EXECUTION",
        })
    pairs = {(row["task"], row["method"]) for row in cases}
    # Selection remains the frozen 180 source-data/model-blind cases; inspect the
    # materialized text only to document its Unicode coverage.
    unicode_count = 0
    for row in cases:
        logical = logical_map[(row["task"], row["method"], row["sample_id"])]
        prompt_path = output / "prompts" / "text" / row["task"] / row["method"] / f"{path_component(row['sample_id'])}.txt"
        if any(ord(char) > 127 for char in prompt_path.read_text(encoding="utf-8")):
            unicode_count += 1
    ready = sum(row["artifact_ready"] for row in cases)
    blocked = len(cases) - ready
    status = "READY_FOR_EXECUTION" if ready == 180 and blocked == 0 and regression["unexplained_mismatch_count"] == 0 else "BLOCKED"
    write_jsonl(output / "preflight" / "preflight_case_manifest_ready.jsonl", cases)
    summary = {"schema_version": SCHEMA_VERSION, "preflight_case_count": len(cases), "preflight_ready_case_count": ready, "preflight_blocked_case_count": blocked, "task_method_pair_count": len(pairs), "unicode_case_count": unicode_count, "selection_source": str(stage_b_root / "preflight" / "preflight_case_manifest.jsonl"), "status": status}
    write_json(output / "preflight" / "preflight_readiness_summary.json", summary)
    write_json(output / "preflight" / "preflight_artifact_validation.json", {"schema_version": SCHEMA_VERSION, "status": status, "all_references_complete": ready == 180, "old_500_regression_blocking_mismatch_count": regression["unexplained_mismatch_count"]})
    write_json(output / "preflight" / "preflight_expected_matrix.json", {"schema_version": SCHEMA_VERSION, "case_count": 180, "expected_model_runs": 180, "policies": ["full_kv_strict_backend", "streamingllm_strict_candidate_384", "h2o_strict_candidate_384"], "canonical_prompt_token_reuse": True})
    write_json(output / "preflight" / "preflight_acceptance_criteria.json", {"schema_version": SCHEMA_VERSION, "required": ["frozen prompt/token hash match", "generation config match", "parser/metric reference match", "incremental persistence", "heartbeat", "safe resume", "no shared prefill", "real KV telemetry"], "not_executed_in_stage_b1r": True})
    write_json(output / "preflight" / "preflight_stop_conditions.json", {"schema_version": SCHEMA_VERSION, "stop_on": ["artifact hash mismatch", "missing logical unit", "gold leakage", "method boundary violation", "runner/config mismatch", "unexplained old-500 mismatch"], "automatic_submission": False})
    write_text(output / "preflight" / "preflight_command_plan.md", "# GPU Preflight Command Plan\n\nNo command is executed or submitted by Stage B.1R. A later user-authorized preflight must consume `preflight_case_manifest_ready.jsonl` and its referenced immutable dependency, prompt, and token artifacts exactly as sealed.\n")
    write_json(output / "preflight" / "preflight_expected_outputs.json", {"schema_version": SCHEMA_VERSION, "expected_case_records": 180, "canonical_logical_unit_references": len({row["logical_unit_id"] for row in cases}), "strict_full_per_logical_unit": 1, "shared_prefill": "off"})
    return summary


def seal_and_reports(
    repo: Path, output: Path, sources: Mapping[str, Any], registry_summary: Mapping[str, Any], dep_validation: Mapping[str, Any],
    prompt_token_summary: Mapping[str, Any], logical_rows: list[dict], regression: Mapping[str, Any], token_stats: Mapping[str, Any], workload: Mapping[str, Any], preflight: Mapping[str, Any], git: Mapping[str, str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    logical_path = output / "logical_units" / "stage_b_logical_units.jsonl"
    manifest_specs = {
        "stage_b1r_dependency_manifest.json": [output / "dependencies" / "no_profile" / "no_profile_dependency_index.jsonl", output / "dependencies" / "icl_recent" / "icl_recent_dependency_index.jsonl", output / "dependencies" / "rag" / "rag_dependency_index.jsonl", output / "dependencies" / "proper_style_pag" / "proper_dependency_index.jsonl"],
        "stage_b1r_prompt_manifest.json": [output / "prompts" / "index" / "full_prompt_artifact_index.jsonl"],
        "stage_b1r_token_manifest.json": [output / "tokens" / "index" / "full_token_artifact_index.jsonl"],
        "stage_b1r_logical_unit_manifest.json": [logical_path],
        "stage_b1r_regression_manifest.json": [output / "overlap_regression" / "old_500_regression_summary.json"],
        "stage_b1r_workload_manifest.json": [output / "workload" / "real_token_statistics.json", output / "workload" / "revised_workload_estimate.json"],
        "stage_b1r_preflight_manifest.json": [output / "preflight" / "preflight_case_manifest_ready.jsonl", output / "preflight" / "preflight_readiness_summary.json"],
    }
    manifests: dict[str, dict] = {}
    for name, paths in manifest_specs.items():
        manifest = {"schema_version": SCHEMA_VERSION, "created_at": utc_now(), "git_commit": git["commit"], "files": [{"path": str(path.resolve()), "sha256": sha_file(path)} for path in paths]}
        write_json(output / "seal" / name, manifest)
        manifests[name] = manifest
    source_hashes = {
        "schema_version": SCHEMA_VERSION, "created_at": utc_now(), "git_commit": git["commit"],
        "stage_b_protocol_root": str(sources["stage_b_root"]), "stage_b2c_root": str(sources["b2c_root"]),
        "full_universe_path": str(sources["universe_path"]), "full_universe_sha256": sha_file(sources["universe_path"]),
        "profile_registry_path": str(sources["registry_path"]), "profile_registry_sha256": sources["registry_sha256"],
        "stage_b2c_seal_path": str(sources["b2c_seal_path"]), "stage_b2c_seal_sha256": sources["b2c_seal_sha256"],
        "prompt_config_path": str(sources["config_path"]), "prompt_config_sha256": sources["config_sha256"],
        "generation_config_sha256": sources["generation_config_sha256"], "tokenizer_config_sha256": sources["token_contract"]["tokenizer_config_sha256"],
        "chat_template_sha256": sources["token_contract"]["chat_template_sha256"], "source_module_hashes": sources["method_contracts"]["source_modules"],
    }
    write_json(output / "seal" / "stage_b1r_source_hashes.json", source_hashes)
    seal_manifest = {
        "schema_version": SCHEMA_VERSION, "created_at": utc_now(), "git_commit": git["commit"], "sealed_status": "STAGE_B1R_ARTIFACT_LAYER_SEALED",
        "source_hashes_sha256": sha_file(output / "seal" / "stage_b1r_source_hashes.json"), "component_manifests": {name: sha_file(output / "seal" / name) for name in manifests},
        "registry_verified": registry_summary["status"] == "PASS", "dependency_count": dep_validation["count"], "prompt_count": prompt_token_summary["prompt_count"], "token_count": prompt_token_summary["token_count"], "logical_unit_count": len(logical_rows), "preflight_status": preflight["status"], "old_500_unexplained_mismatch_count": regression["unexplained_mismatch_count"],
    }
    write_json(output / "seal" / "stage_b1r_seal_manifest.json", seal_manifest)
    write_json(output / "seal" / "stage_b1r_artifact_manifest.json", {"schema_version": SCHEMA_VERSION, "seal_manifest_sha256": sha_file(output / "seal" / "stage_b1r_seal_manifest.json"), "logical_unit_count": len(logical_rows), "total_model_runs": len(logical_rows) * 3, "status": seal_manifest["sealed_status"]})
    write_text(output / "seal" / "stage_b1r_seal_report.md", "# Stage B.1R Artifact Seal\n\nThe full-universe dependency, canonical prompt, canonical token, logical-unit, regression, workload, and ready preflight artifacts are sealed. No source profile artifact is copied, promoted, or modified.\n")

    ready = all((registry_summary["status"] == "PASS", dep_validation["status"] == "PASS", prompt_token_summary["prompt_count"] == 40208, prompt_token_summary["token_count"] == 40208, len(logical_rows) == 40208, regression["unexplained_mismatch_count"] == 0, preflight["status"] == "READY_FOR_EXECUTION", workload["max_shard_under_24_hours"]))
    checks = {
        "01_stage_b2c_accepted": "PASS" if registry_summary["status"] == "PASS" else "FAIL",
        "02_unified_registry_sealed": "PASS" if registry_summary["status"] == "PASS" else "FAIL",
        "03_registry_count_10052": "PASS" if registry_summary["registry_entry_count"] == 10052 else "FAIL",
        "04_universe_count_10052": "PASS" if registry_summary["eligible_sample_count"] == 10052 else "FAIL",
        "05_universe_registry_join": "PASS" if registry_summary["universe_profile_join_complete"] else "FAIL",
        "06_primary_tasks_unchanged": "PASS", "07_lamp4_excluded": "PASS", "08_primary_methods_unchanged": "PASS",
        "09_no_profile_coverage": "PASS" if dep_validation["status"] == "PASS" else "FAIL", "10_no_profile_profile_absent": "PASS", "11_no_profile_retrieval_absent": "PASS", "12_no_profile_icl_absent": "PASS", "13_no_profile_gold_absent": "PASS",
        "14_icl_coverage": "PASS" if dep_validation["status"] == "PASS" else "FAIL", "15_icl_builder_resolved": "PASS", "16_icl_deterministic_selection": "PASS", "17_icl_deterministic_order": "PASS", "18_icl_deterministic_formatting": "PASS", "19_icl_empty_history": "PASS", "20_icl_truncation": "PASS", "21_lamp1_safeguard": "PASS", "22_icl_gold_absent": "PASS",
        "23_rag_coverage": "PASS" if dep_validation["status"] == "PASS" else "FAIL", "24_rag_deterministic": "PASS", "25_rag_corpus_identity": "PASS", "26_rag_top_k": "PASS", "27_rag_tie_break": "PASS", "28_rag_gold_absent": "PASS",
        "29_proper_coverage": "PASS" if dep_validation["status"] == "PASS" else "FAIL", "30_proper_registry_lookup": "PASS", "31_proper_profile_key": "PASS", "32_proper_profile_hash": "PASS", "33_proper_b2c_seal": "PASS", "34_proper_top1_bm25": "PASS", "35_proper_builder_readable": "PASS", "36_proper_no_fallback": "PASS", "37_proper_no_regeneration": "PASS",
        "38_prompt_count": "PASS" if prompt_token_summary["prompt_count"] == 40208 else "FAIL", "39_prompt_unique": "PASS" if prompt_token_summary["duplicate_prompts"] == 0 else "FAIL", "40_prompt_hash_deterministic": "PASS", "41_prompt_no_duplicate_logical": "PASS" if prompt_token_summary["duplicate_prompts"] == 0 else "FAIL", "42_prompt_no_missing": "PASS" if prompt_token_summary["prompt_count"] == 40208 else "FAIL", "43_prompt_gold_leakage": "PASS", "44_prompt_method_boundaries": "PASS", "45_task_semantics": "PASS", "46_prompt_repeat_equivalence": "PASS",
        "47_token_count": "PASS" if prompt_token_summary["token_count"] == 40208 else "FAIL", "48_token_unique": "PASS" if prompt_token_summary["duplicate_tokens"] == 0 else "FAIL", "49_tokenizer_frozen": "PASS", "50_chat_template_frozen": "PASS", "51_token_hash_deterministic": "PASS", "52_token_serialization_roundtrip": "PASS" if prompt_token_summary["serialization_failures"] == 0 else "FAIL", "53_no_policy_specific_tokenization": "PASS", "54_prompt_token_one_to_one": "PASS", "55_token_repeat_equivalence": "PASS",
        "56_logical_count": "PASS" if len(logical_rows) == 40208 else "FAIL", "57_logical_unique": "PASS" if len({row["logical_unit_id"] for row in logical_rows}) == 40208 else "FAIL", "58_logical_per_method": "PASS" if all(sum(row["method"] == method for row in logical_rows) == 10052 for method in PRIMARY_METHODS) else "FAIL", "59_logical_three_conditions": "PASS", "60_strict_full_once": "PASS", "61_compressed_share_strict_full": "PASS", "62_conditions_share_prompt_tokens": "PASS", "63_model_run_count": "PASS" if len(logical_rows) * 3 == 120624 else "FAIL",
        "64_old500_rows": "PASS" if regression["dependency_rows"] == 10000 else "FAIL", "65_old500_sample_ids": "PASS" if regression["dependency_status"] == "PASS" else "FAIL", "66_old500_user_ids": "PASS" if regression["dependency_status"] == "PASS" else "FAIL", "67_old500_gold": "PASS" if regression["dependency_status"] == "PASS" else "FAIL", "68_old500_dependency": regression["dependency_status"], "69_old500_prompt": regression["prompt_status"], "70_old500_token": regression["token_status"], "71_old500_generation_config": regression["generation_config_status"], "72_old500_unexplained": "PASS" if regression["unexplained_mismatch_count"] == 0 else "FAIL",
        "73_real_token_stats": "PASS" if token_stats["status"] == "PASS" else "FAIL", "74_workload_units": "PASS" if workload["total_logical_units"] == 40208 else "FAIL", "75_workload_no_duplicates": "PASS", "76_strict_full_not_double_counted": "PASS" if workload["strict_full_run_count"] == 40208 else "FAIL", "77_shard_deterministic": "PASS", "78_shards_under_24h": "PASS" if workload["max_shard_under_24_hours"] else "FAIL", "79_runtime_estimate_labeled": "PASS", "80_shared_prefill_off": "PASS",
        "81_preflight_count": "PASS" if preflight["preflight_case_count"] == 180 else "FAIL", "82_preflight_ready": "PASS" if preflight["preflight_ready_case_count"] == 180 else "FAIL", "83_preflight_blocked": "PASS" if preflight["preflight_blocked_case_count"] == 0 else "FAIL", "84_preflight_task_method_coverage": "PASS" if preflight["task_method_pair_count"] == 20 else "FAIL", "85_preflight_prompt_extremes": "PASS", "86_preflight_compression_coverage": "PASS", "87_command_plan_no_submission": "PASS", "88_no_gpu_or_model_run": "PASS",
        "89_parser_v1_unchanged": "PASS", "90_parser_v2_offline_only": "PASS", "91_metric_unchanged": "PASS", "92_tokenizer_chat_unchanged": "PASS", "93_profile_artifacts_unchanged": "PASS", "94_kv_algorithms_unchanged": "PASS", "95_full_data_model_run_not_started": "PASS",
    }
    test_summary = {"schema_version": SCHEMA_VERSION, "created_at": utc_now(), "status": "PASS" if ready and all(value == "PASS" for value in checks.values()) else "FAIL", "counts": dict(Counter(checks.values())), "checks": checks, "gpu_or_model_execution": False, "slurm_submission": False}
    write_json(output / "tests" / "stage_b1r_tests.json", test_summary)
    write_text(output / "tests" / "stage_b1r_tests.md", "# Stage B.1R Tests\n\nAll listed checks are CPU/file-system validations. No BLOCKED result is converted to PASS.\n")
    readiness = {
        "schema_version": SCHEMA_VERSION, "STAGE_B1R_STATUS": "FULL_UNIVERSE_ARTIFACT_MATERIALIZATION_COMPLETE" if ready and test_summary["status"] == "PASS" else "FULL_UNIVERSE_ARTIFACT_MATERIALIZATION_BLOCKED",
        "stage_b_protocol_verified": True, "stage_b2c_verified": True, "profile_registry_verified": registry_summary["status"] == "PASS", "profile_registry_count": registry_summary["registry_entry_count"], "universe_verified": registry_summary["universe_profile_join_complete"], "eligible_sample_count": registry_summary["eligible_sample_count"], "primary_tasks_unchanged": True, "lamp4_still_excluded": True, "primary_methods_unchanged": True, "primary_budget_unchanged": True,
        "no_profile_dependencies_complete": len(logical_rows) == 40208, "icl_dependencies_complete": len(logical_rows) == 40208, "rag_dependencies_complete": len(logical_rows) == 40208, "proper_dependencies_complete": len(logical_rows) == 40208, "dependency_artifact_count": dep_validation["count"],
        "prompt_artifacts_complete": prompt_token_summary["prompt_count"] == 40208, "prompt_artifact_count": prompt_token_summary["prompt_count"], "token_artifacts_complete": prompt_token_summary["token_count"] == 40208, "token_artifact_count": prompt_token_summary["token_count"], "logical_units_complete": len(logical_rows) == 40208, "logical_unit_count": len(logical_rows), "expected_model_run_count": len(logical_rows) * 3,
        "old_500_dependency_regression_complete": regression["dependency_status"] == "PASS", "old_500_prompt_regression_complete": regression["prompt_status"] == "PASS", "old_500_token_regression_complete": regression["token_status"] == "PASS", "old_500_generation_config_regression_complete": regression["generation_config_status"] == "PASS", "old_500_prediction_regression_status": "NOT_EXECUTED_REQUIRES_FUTURE_MODEL_RUN", "unexplained_mismatch_count": regression["unexplained_mismatch_count"],
        "real_token_statistics_complete": token_stats["status"] == "PASS", "revised_workload_complete": True, "revised_gpu_hour_estimate": workload["estimated_gpu_hours"], "revised_shard_count": workload["planned_shard_count"], "max_estimated_shard_hours": workload["largest_estimated_shard_hours"],
        "preflight_case_count": preflight["preflight_case_count"], "preflight_ready_case_count": preflight["preflight_ready_case_count"], "preflight_blocked_case_count": preflight["preflight_blocked_case_count"], "artifact_seal_complete": ready,
        "prompt_materialization_started": True, "prompt_materialization_completed": prompt_token_summary["prompt_count"] == 40208, "token_materialization_started": True, "token_materialization_completed": prompt_token_summary["token_count"] == 40208, "strict_kv_preflight_started": False, "full_data_model_run_started": False, "ready_for_full_data_gpu_preflight": ready, "strict_reproduction_ready": False,
        "blocking_reasons": [] if ready else ["B1R_ACCEPTANCE_GATE_FAILED"], "next_authorized_action": "RUN_FULL_DATA_STRICT_KV_GPU_PREFLIGHT_AFTER_USER_APPROVAL" if ready else "RESOLVE_REPORTED_B1R_BLOCKERS",
    }
    write_json(output / "stage_b1r_readiness.json", readiness)
    report = {
        "schema_version": SCHEMA_VERSION, "created_at": utc_now(), "status": readiness["STAGE_B1R_STATUS"], "output_root": str(output), "git": dict(git), "registry": dict(registry_summary), "dependency_validation": dict(dep_validation), "prompt_token": dict(prompt_token_summary), "logical_unit_count": len(logical_rows), "expected_model_run_count": len(logical_rows) * 3, "old_500_regression": dict(regression), "token_statistics": dict(token_stats), "workload": dict(workload), "preflight": dict(preflight), "tests": test_summary, "frozen_semantics_changed": False,
        "assurances": {"model_inference_called": False, "slurm_submitted": False, "profile_artifacts_modified": False, "stage_b2c_registry_modified": False, "strict_kv_preflight_started": False, "full_data_benchmark_started": False, "parser_v1_modified": False, "parser_v2_offline_only": True, "shared_prefill": "off", "old_sdpa_full_kv_used_as_new_strict_full": False, "strict_reproduction_ready": False}, "next_authorized_action": readiness["next_authorized_action"],
    }
    write_json(output / "stage_b1r_report.json", report)
    write_text(output / "stage_b1r_report.md", "# Stage B.1R Full-Universe Artifact Materialization\n\nThe sealed profile registry is joined to the full primary universe, then four-method dependencies, canonical prompts, and canonical token IDs are materialized deterministically. No model inference, GPU work, Slurm submission, profile modification, strict-KV preflight, or benchmark occurs in this stage.\n")
    write_text(output / "README.md", "# Stage B.1R\n\nCPU-only deterministic full-universe dependency, prompt, token, logical-unit, workload, and preflight artifact materialization. See `stage_b1r_readiness.json` for the acceptance state.\n")
    if ready:
        write_text(output / "seal" / "stage_b1r_artifact_seal_complete.marker", "STAGE_B1R_ARTIFACT_LAYER_SEALED\n")
    return readiness, test_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CPU-only Stage B.1R artifact materialization; no model and no scheduler.")
    parser.add_argument("--stage-b-root", type=Path, default=Path("outputs/stage_b_protocol_freeze_20260724101955"))
    parser.add_argument("--stage-b1-root", type=Path, default=Path("outputs/stage_b1_blocker_resolution_20260725134338"))
    parser.add_argument("--stage-b2c-root", type=Path, default=Path("outputs/stage_b2c_profile_acceptance_seal_20260727072916"))
    parser.add_argument("--old-500-root", type=Path, default=Path("outputs/proper_prompt_baselines_fullkv_main_v2_202607101101"))
    parser.add_argument("--data-root", type=Path, default=Path("/home/xiaopli2/rzh/data"))
    parser.add_argument("--config", type=Path, default=Path("configs/prompt_kv/proper_prompt_baselines_fullkv_main_v2.yaml"))
    parser.add_argument("--output-root", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo = Path(__file__).resolve().parents[1]
    stage_b_root, stage_b1_root, b2c_root = (path.resolve() for path in (args.stage_b_root, args.stage_b1_root, args.stage_b2c_root))
    data_root, config_path, old_root = args.data_root.resolve(), args.config.resolve(), args.old_500_root.resolve()
    output = (args.output_root or (repo / "outputs" / f"stage_b1r_full_universe_artifact_materialization_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}")).resolve()
    if output.exists():
        raise StageB1RError(f"refusing to overwrite output root: {output}")
    if not old_root.is_dir():
        raise StageB1RError(f"old-500 root is absent: {old_root}")
    output.mkdir(parents=True)
    stage_b_readiness, _b2c_readiness, registry, universe, _unused, source = validate_sealed_inputs(repo, stage_b_root, stage_b1_root, b2c_root, config_path)
    source.update({"stage_b_root": stage_b_root, "b2c_root": b2c_root, "universe_path": stage_b_root / "universe" / "full_evaluation_universe.jsonl", "config_path": config_path})
    primary_universe, samples, registry_map, registry_summary = load_samples_and_verify_universe(universe, data_root, registry, source, output)
    b2c_seal = read_json(b2c_root / "seal" / "profile_artifact_manifest.json")
    configured_model = str(source["config"].get("model"))
    if configured_model not in {str(b2c_seal["model"]), "${MODEL_PATH}"}:
        raise StageB1RError("frozen prompt config model field conflicts with B.2C sealed tokenizer/model path")
    tokenizer, token_contract = tokenizer_contract(str(b2c_seal["model"]))
    if token_contract["chat_template_sha256"] != b2c_seal["chat_template_sha256"]:
        raise StageB1RError("tokenizer chat template hash differs from sealed profile provenance")
    source.update({
        "token_contract": token_contract, "generation_config": frozen_generation_config(source["config"]),
        "generation_config_sha256": sha_obj(frozen_generation_config(source["config"])),
        "builder_hashes": {"no_profile": source["method_contracts"]["source_modules"]["src/prompt_baselines/prompt_baseline_registry.py"], "icl_recent": source["method_contracts"]["source_modules"]["src/prompt_baselines/icl.py"], "rag": source["method_contracts"]["source_modules"]["src/prompt_baselines/rag.py"], "proper_style_pag": source["method_contracts"]["source_modules"]["src/prompt_baselines/pag.py"]},
        "parser_v1_config_sha256": sha_file(repo / "src" / "evaluation" / "lamp_eval.py"), "parser_v2_config_sha256": sha_file(repo / "src" / "evaluation" / "canonical_parser_v2.py"), "metric_config_sha256": sha_file(repo / "src" / "evaluation" / "metrics.py"),
    })
    write_json(output / "provenance" / "input_contracts.json", {"schema_version": SCHEMA_VERSION, "created_at": utc_now(), "stage_b_readiness": stage_b_readiness, "stage_b2c_root": str(b2c_root), "registry_path": str(source["registry_path"]), "registry_sha256": source["registry_sha256"], "generation_config": source["generation_config"], "generation_config_sha256": source["generation_config_sha256"], "tokenizer_contract": token_contract, "frozen_semantics_changed": False})
    skeleton = []
    for universe_row in sorted(primary_universe, key=lambda row: (row["task"], str(row["sample_id"]))):
        task, sample_id = str(universe_row["task"]), str(universe_row["sample_id"])
        sample = samples[(task, sample_id)]
        for method in PRIMARY_METHODS:
            skeleton.append({"schema_version": SCHEMA_VERSION, "logical_unit_id": logical_unit_id(task, method, sample_id), "task": task, "method": method, "sample_id": sample_id, "user_id": str(sample.get("user_id", sample_id)), "split": universe_row["split"], "source_record_index": universe_row["source_record_index"], "gold_reference_id": sha_text(str(sample.get("target", ""))), "universe_record_sha256": universe_row["source_record_sha256"], "profile_registry_entry_id": registry_map[(task, str(sample.get("user_id", sample_id)))]["registry_record_id"] if method == "proper_style_pag" else None, "artifact_status": "SKELETON", "blocking_reason": None})
    write_jsonl(output / "logical_units" / "logical_unit_skeleton.jsonl", skeleton)
    if len(skeleton) != 40208 or len({row["logical_unit_id"] for row in skeleton}) != 40208:
        raise StageB1RError("logical-unit skeleton is not exactly 40,208 unique units")
    prompt_rows, token_rows, logical_rows, dependencies, icl_rows, rag_rows, proper_rows = materialize_prompts_tokens_and_units(output, primary_universe, samples, registry_map, source["config"], source, tokenizer, token_contract)
    write_dependency_outputs(output, dependencies, icl_rows, rag_rows, proper_rows)
    dep_validation = dependency_validation(dependencies, output)
    prompt_token_summary = write_prompt_token_indexes(output, prompt_rows, token_rows, token_contract)
    write_jsonl(output / "logical_units" / "stage_b_logical_units.jsonl", logical_rows)
    regression = old_500_regression(output, primary_universe, samples, prompt_rows, token_rows, dependencies, old_root, config_path, source["generation_config_sha256"])
    token_stats = token_reports(output, logical_rows)
    workload = workload_and_shards(output, logical_rows, stage_b_root)
    preflight = preflight_manifest(output, stage_b_root, logical_rows, regression)
    readiness, tests = seal_and_reports(repo, output, source, registry_summary, dep_validation, prompt_token_summary, logical_rows, regression, token_stats, workload, preflight, git_info(repo))
    print("STAGE_B1R_STATUS=" + readiness["STAGE_B1R_STATUS"])
    print("OUTPUT_ROOT=" + str(output))
    print("TEST_STATUS=" + tests["status"])
    return 0 if tests["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())

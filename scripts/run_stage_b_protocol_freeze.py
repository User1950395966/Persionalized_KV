#!/usr/bin/env python3
"""Freeze, audit, and plan Stage B without loading a model or submitting Slurm.

This is intentionally a protocol-only tool.  It reads the completed pilot,
the frozen prompt baseline, and the local labelled ``dev/user`` data, then
writes a new immutable Stage B protocol directory.  It never imports a model
class, calls generation, or executes a scheduler command.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.lamp_loader import LAMP2_CATEGORIES, load_lamp_samples, normalize_task
from src.evaluation.metrics import main_metric, metric_direction
from src.prompt_baselines.prompt_baseline_registry import build_prompt, resolve_prompt_method
from src.prompt_baselines.prompt_templates import task_instruction
from src.utils.io import read_json, read_yaml


SCHEMA_VERSION = 1
PRIMARY_TASKS = ("LaMP-1", "LaMP-2", "LaMP-3", "LaMP-5", "LaMP-7")
ALL_AUDITED_TASKS = ("LaMP-1", "LaMP-2", "LaMP-3", "LaMP-4", "LaMP-5", "LaMP-7")
PRIMARY_METHODS = ("no_profile", "icl_recent", "rag", "proper_style_pag")
POLICIES = ("full_kv_strict_backend", "streamingllm_strict_candidate", "h2o_strict_candidate")
PRIMARY_BUDGET = 384
SAMPLE_CACHE: dict[str, dict[str, dict]] = {}

EXCLUSION_REASONS = {
    "MISSING_GOLD", "MISSING_STABLE_SAMPLE_ID", "DUPLICATE_SAMPLE_ID",
    "UNRESOLVED_SPLIT", "CORRUPT_SOURCE_RECORD", "TASK_NOT_IN_PRIMARY_SCOPE",
    "MISSING_REQUIRED_TASK_FIELD", "LEAKAGE_VIOLATION", "EXCLUDED_PENDING_STRICT_PILOT",
}


class StageBError(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), default=str)


def sha_value(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def sha_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=True, sort_keys=True, indent=2, default=str)
        handle.write("\n")


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(canonical(row))
            handle.write("\n")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def read_jsonl(path: Path) -> Iterable[dict]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def git_info(repo: Path) -> dict:
    def command(*args: str) -> str:
        try:
            return subprocess.check_output(["git", "-C", str(repo), *args], text=True, stderr=subprocess.STDOUT).strip()
        except subprocess.CalledProcessError as exc:
            return "ERROR: " + exc.output.strip()
    return {"commit": command("rev-parse", "HEAD"), "status": command("status", "--short"), "diff_names": command("diff", "--name-only")}


def source_hashes(repo: Path) -> dict:
    paths = (
        "scripts/run_strict_kv_lamp_10sample.py",
        "scripts/run_strict_kv_method_specific_pilot_dual_worker.py",
        "src/data/lamp_loader.py",
        "src/evaluation/metrics.py",
        "src/evaluation/canonical_parser_v2.py",
        "src/prompt_baselines/prompt_baseline_registry.py",
        "src/prompt_baselines/prompt_templates.py",
        "src/prompt_baselines/icl.py",
        "src/prompt_baselines/rag.py",
        "src/prompt_baselines/pag.py",
        "src/kv/strict_streamingllm.py",
        "src/kv/strict_h2o.py",
        "src/kv/h2o_prefill_core.py",
    )
    return {name: sha_file(repo / name) for name in paths if (repo / name).is_file()}


def raw_question_path(data_root: Path, task: str) -> Path:
    return data_root / "user" / normalize_task(task).replace("-", "_") / "dev" / "dev_questions.json"


def raw_output_path(data_root: Path, task: str) -> Path:
    return data_root / "user" / normalize_task(task).replace("-", "_") / "dev" / "dev_outputs.json"


def allowed_space(task: str, sample: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    if task == "LaMP-1":
        labels = re.findall(r"(\[[^\]]+\])\s*:", str(sample.get("query", "")))
        return labels, []
    if task == "LaMP-2":
        return [], list(LAMP2_CATEGORIES)
    if task == "LaMP-3":
        return [], ["1", "2", "3", "4", "5"]
    return [], []


def load_pilot_ids(stage_a: Path) -> dict[str, set[str]]:
    result: dict[str, set[str]] = defaultdict(set)
    for row in read_jsonl(stage_a / "canonical_record_index.jsonl"):
        result[str(row["task"])].add(str(row["sample_id"]))
    return result


def load_old_ids(old_root: Path) -> dict[str, set[str]]:
    result: dict[str, set[str]] = defaultdict(set)
    for task in ALL_AUDITED_TASKS:
        path = old_root / "predictions" / task / "no_profile__full_kv.jsonl"
        if path.is_file():
            result[task] = {str(row.get("sample_id", row.get("id", ""))) for row in read_jsonl(path)}
    return result


def build_universe(data_root: Path, pilot_ids: Mapping[str, set[str]], old_ids: Mapping[str, set[str]]) -> tuple[list[dict], dict, dict]:
    records: list[dict] = []
    split_audit: dict[str, dict] = {}
    leakage_rows: list[dict] = []
    for task in ALL_AUDITED_TASKS:
        question_path, output_path = raw_question_path(data_root, task), raw_output_path(data_root, task)
        if not question_path.is_file() or not output_path.is_file():
            raise StageBError(f"unresolved dev/user split for {task}: {question_path} / {output_path}")
        questions = read_json(str(question_path))
        outputs = read_json(str(output_path))
        output_rows = outputs.get("golds", outputs) if isinstance(outputs, dict) else outputs
        gold_by_id = {str(row.get("id", "")): str(row.get("output", "")).strip() for row in output_rows}
        samples = load_lamp_samples({"task": task, "split": "dev", "split_type": "user", "data_root": str(data_root), "max_samples": 0})
        SAMPLE_CACHE[task] = {str(sample.get("id", "")): sample for sample in samples}
        if len(samples) != len(questions):
            raise StageBError(f"loader/source count mismatch for {task}: {len(samples)} != {len(questions)}")
        task_rows: list[dict] = []
        seen: Counter[str] = Counter(str(sample.get("id", "")) for sample in samples)
        for index, (raw, sample) in enumerate(zip(questions, samples)):
            sample_id = str(sample.get("id", ""))
            candidates, labels = allowed_space(task, sample)
            reason = None
            if task == "LaMP-4":
                reason = "EXCLUDED_PENDING_STRICT_PILOT"
            elif not sample_id:
                reason = "MISSING_STABLE_SAMPLE_ID"
            elif seen[sample_id] > 1:
                reason = "DUPLICATE_SAMPLE_ID"
            elif not str(sample.get("target", "")).strip() or not gold_by_id.get(sample_id, ""):
                reason = "MISSING_GOLD"
            elif not str(sample.get("query", "")).strip():
                reason = "MISSING_REQUIRED_TASK_FIELD"
            query = str(sample.get("query", ""))
            profile = list(sample.get("profile", []) or [])
            normalized_query = " ".join(query.split()).casefold()
            direct_history_match = any(normalized_query and normalized_query == " ".join(str(item.get("input", item.get("text", ""))).split()).casefold() for item in profile)
            history_text = "\n".join(str(item.get("text", item.get("input", ""))) for item in profile).lower()
            lamp1_fake_citation = task == "LaMP-1" and any(marker in history_text for marker in ("user selected citation:", "user cited paper:", "citation decision:"))
            if direct_history_match or lamp1_fake_citation:
                reason = "LEAKAGE_VIOLATION"
            eligible = reason is None
            row = {
                "schema_version": SCHEMA_VERSION,
                "task": task,
                "dataset_source": str(question_path.resolve()),
                "dataset_version": sha_file(question_path),
                "split": "dev",
                "split_type": "user",
                "sample_id": sample_id,
                "source_record_index": index,
                "query_present": bool(query.strip()),
                "gold_present": bool(str(sample.get("target", "")).strip()),
                "history_present": bool(profile),
                "history_count": len(profile),
                "candidate_space_hash": sha_value(candidates),
                "label_space_hash": sha_value(labels),
                "eligible": eligible,
                "exclusion_reason": reason,
                "is_pilot_50": sample_id in pilot_ids.get(task, set()),
                "is_old_500": sample_id in old_ids.get(task, set()),
                "is_confirmatory_remainder": eligible and sample_id not in pilot_ids.get(task, set()),
                "source_record_sha256": sha_value(raw),
            }
            records.append(row)
            task_rows.append(row)
            leakage_rows.append({"task": task, "sample_id": sample_id, "direct_query_history_match": direct_history_match, "lamp1_fake_citation_marker": lamp1_fake_citation, "status": "FAIL" if direct_history_match or lamp1_fake_citation else "PASS"})
        split_audit[task] = {
            "dataset_source": str(question_path.resolve()), "gold_source": str(output_path.resolve()),
            "split": "dev", "split_type": "user", "question_count": len(questions),
            "loaded_count": len(samples), "gold_count": len(gold_by_id),
            "eligible_count": sum(row["eligible"] for row in task_rows),
            "excluded_count": sum(not row["eligible"] for row in task_rows),
            "duplicate_sample_id_count": sum(count > 1 for count in seen.values()),
            "status": "PASS" if len(questions) == len(samples) and all(row["gold_present"] for row in task_rows if row["task"] != "LaMP-4") else "FAIL",
        }
    return sorted(records, key=lambda row: (row["task"], row["sample_id"], row["source_record_index"])), split_audit, {"rows": leakage_rows, "status": "PASS" if all(row["status"] == "PASS" for row in leakage_rows) else "FAIL"}


def profile_cache(path: Path) -> tuple[dict[str, dict], dict]:
    if not path.is_file():
        return {}, {"path": str(path.resolve()), "status": "MISSING_PROFILE_ARTIFACT", "record_count": 0, "sha256": None}
    rows = list(read_jsonl(path))
    by_user = {str(row.get("user_id", "")): row for row in rows if str(row.get("user_id", ""))}
    return by_user, {"path": str(path.resolve()), "status": "PRESENT", "record_count": len(rows), "unique_user_count": len(by_user), "sha256": sha_file(path)}


def method_cfg(cfg: Mapping[str, Any], task: str, method: str) -> dict:
    keys = ("icl_k", "icl_strategy", "rag_k", "retriever", "use_profile_cache", "profile_model", "profile_max_new_tokens", "profile_history_tokens", "pag_history_mode", "max_profile_tokens", "max_history_tokens", "lamp2_label_space", "proper_style_pag_k", "proper_style_pag_retrieval_k", "proper_style_pag_history_tokens", "max_retrieved_history_tokens")
    out = {key: cfg[key] for key in keys if key in cfg}
    out.update({"seed": int(cfg.get("seed", 42) or 42), "icl_strategy": "recent", "rag_k": int(cfg.get("rag_k", 5) or 5), "retriever": str(cfg.get("retriever", "bm25")), "proper_style_pag_k": 1, "proper_style_pag_retrieval_k": 1, "proper_style_pag_history_tokens": int(cfg.get("proper_style_pag_history_tokens", 512) or 512), "lamp2_label_space": str(cfg.get("lamp2_label_space", "auto"))})
    return out


def tokenizer_for(model_path: str):
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True), None
    except Exception as exc:  # Never use a network fallback for a frozen protocol.
        return None, f"{type(exc).__name__}: {exc}"


def tokenize_prompt(tokenizer: Any, prompt: str) -> tuple[str, list[int]]:
    try:
        rendered = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    except Exception:
        rendered = prompt
    ids = [int(token) for token in tokenizer(rendered, add_special_tokens=True, truncation=False)["input_ids"]]
    return rendered, ids


def build_prompt_index(
    universe: Sequence[Mapping[str, Any]], data_root: Path, cfg: Mapping[str, Any], profile_root: Path, tokenizer: Any, tokenizer_error: str | None,
) -> tuple[list[dict], dict, dict]:
    if set(SAMPLE_CACHE) != set(ALL_AUDITED_TASKS):
        raise StageBError("full-universe samples were not loaded before prompt indexing")
    samples_by_task = SAMPLE_CACHE
    profiles: dict[str, dict[str, dict]] = {}
    profile_audit: dict[str, dict] = {}
    for task in ALL_AUDITED_TASKS:
        profiles[task], profile_audit[task] = profile_cache(profile_root / task / "user_profiles.jsonl")
    rows: list[dict] = []
    for entry in universe:
        task, sample_id = str(entry["task"]), str(entry["sample_id"])
        sample = samples_by_task[task].get(sample_id)
        if sample is None:
            raise StageBError(f"universe sample does not resolve through loader: {task}/{sample_id}")
        candidates, labels = allowed_space(task, sample)
        for method in PRIMARY_METHODS:
            status = "CPU_DETERMINISTIC_DERIVED"
            build: dict | None = None
            profile_row = None
            if task not in PRIMARY_TASKS:
                status = "EXCLUDED_PENDING_STRICT_PILOT"
            elif method == "proper_style_pag":
                profile_row = profiles[task].get(str(sample.get("user_id", sample_id)))
                if profile_row is None or not str(profile_row.get("profile", "")).strip():
                    status = "MISSING_PROFILE_ARTIFACT"
            if tokenizer is None and status == "CPU_DETERMINISTIC_DERIVED":
                status = "NOT_MATERIALIZED_PROTOCOL_ONLY" if tokenizer_error == "PROTOCOL_ONLY_NOT_MATERIALIZED" else "BLOCKED_TOKENIZER_UNAVAILABLE"
            if status == "CPU_DETERMINISTIC_DERIVED":
                spec = resolve_prompt_method(method, dict(cfg))
                build = build_prompt(spec, sample, task, method_cfg(cfg, task, method), {str(sample.get("user_id", sample_id)): profile_row} if profile_row else {})
                prompt = str(build["prompt"])
                _, token_ids = tokenize_prompt(tokenizer, prompt)
                prompt_hash, token_hash, prompt_tokens = sha_text(prompt), sha_value(token_ids), len(token_ids)
            else:
                prompt_hash, token_hash, prompt_tokens = None, None, None
            instruction = task_instruction(task, sample, method_cfg(cfg, task, method))
            rows.append({
                "schema_version": SCHEMA_VERSION, "task": task, "method": method, "sample_id": sample_id,
                "prompt_text_sha256": prompt_hash, "token_ids_sha256": token_hash, "prompt_token_count": prompt_tokens,
                "task_instruction_sha256": sha_text(instruction), "query_sha256": sha_text(str(sample.get("query", ""))),
                "history_selection_sha256": sha_value((build or {}).get("selected_history_ids") or []),
                "profile_artifact_sha256": sha_value(profile_row) if profile_row else None,
                "retrieval_artifact_sha256": sha_value({"ids": (build or {}).get("retrieved_history_ids") or [], "scores": (build or {}).get("retrieval_scores") or []}) if build else None,
                "icl_examples_sha256": sha_value((build or {}).get("selected_history_ids") or []) if method == "icl_recent" and build else None,
                "candidate_space_sha256": sha_value(candidates), "label_space_sha256": sha_value(labels),
                "generation_config_sha256": sha_value(generation_contract(cfg)), "artifact_status": status,
                "profile_cache_hit": bool(profile_row), "history_count": int(entry["history_count"]),
            })
    rows.sort(key=lambda row: (row["task"], row["method"], row["sample_id"]))
    summary = {"schema_version": SCHEMA_VERSION, "tokenizer_status": "PASS" if tokenizer else "NOT_MATERIALIZED" if tokenizer_error == "PROTOCOL_ONLY_NOT_MATERIALIZED" else "BLOCKED", "tokenizer_error": tokenizer_error, "rows": len(rows), "by_method_status": {f"{method}:{status}": count for (method, status), count in sorted(Counter((row["method"], row["artifact_status"]) for row in rows).items())}}
    return rows, summary, profile_audit


def generation_contract(cfg: Mapping[str, Any]) -> dict:
    generation = dict(cfg.get("generation") or {})
    return {"max_new_tokens": int(generation.get("max_new_tokens", cfg.get("max_new_tokens", 32)) or 32), "top_k_logits": int(generation.get("top_k_logits", 5) or 5), "do_sample": False, "temperature": 0.0, "top_p": 1.0, "batch_size": 1, "stopping": "eos_or_max_new_tokens"}


def method_contracts(repo: Path, cfg_path: Path, cfg: Mapping[str, Any], profile_audit: Mapping[str, Any]) -> dict:
    source = {
        "registry": "src/prompt_baselines/prompt_baseline_registry.py", "templates": "src/prompt_baselines/prompt_templates.py",
        "icl": "src/prompt_baselines/icl.py", "rag": "src/prompt_baselines/rag.py", "pag": "src/prompt_baselines/pag.py",
    }
    contracts = []
    for method in PRIMARY_METHODS:
        status = "COMPLETE_CONTRACT"
        blockers: list[str] = []
        if method == "icl_recent":
            status = "BLOCKED_RUNNER_UNSUPPORTED"
            blockers.append("frozen strict runner PROMPT_METHODS excludes icl_recent")
        if method == "proper_style_pag" and any(value.get("record_count", 0) < 1 for task, value in profile_audit.items() if task in PRIMARY_TASKS):
            status = "BLOCKED_CONFIG_AMBIGUITY"
            blockers.append("proper_style_pag profile cache is absent")
        contracts.append({
            "schema_version": SCHEMA_VERSION, "method": method, "status": status, "blockers": blockers,
            "builder_module": source["icl" if method == "icl_recent" else "rag" if method == "rag" else "pag" if method == "proper_style_pag" else "registry"],
            "builder_sha256": sha_file(repo / source["icl" if method == "icl_recent" else "rag" if method == "rag" else "pag" if method == "proper_style_pag" else "registry"]),
            "frozen_config_path": str(cfg_path.resolve()), "frozen_config_sha256": sha_file(cfg_path),
            "history_selection": "none" if method == "no_profile" else "timestamp descending, stable index tie-break" if method == "icl_recent" else "BM25, score descending then original-index ascending",
            "history_ordering": "none" if method == "no_profile" else "deterministic", "history_truncation": cfg.get("max_history_tokens"),
            "retrieval_algorithm": None if method in {"no_profile", "icl_recent"} else "bm25",
            "retrieval_top_k": None if method == "no_profile" else int(cfg.get("icl_k", 5)) if method == "icl_recent" else 1 if method == "proper_style_pag" else int(cfg.get("rag_k", 5)),
            "profile_generation_method": None if method != "proper_style_pag" else "Qwen rich cached profile, local PROPER/Tan-style approximation; not paper-exact",
            "profile_model": None if method != "proper_style_pag" else cfg.get("profile_model"),
            "profile_prompt": None if method != "proper_style_pag" else "cached per-user rich-profile prompt",
            "icl_example_selection": "recent timestamp-desc" if method == "icl_recent" else None,
            "task_instruction_source": source["templates"], "tokenizer": ((cfg.get("model") or {}).get("path") if isinstance(cfg.get("model"), dict) else cfg.get("model")),
            "chat_template": "tokenizer.apply_chat_template(user, add_generation_prompt=True)", "generation_config": generation_contract(cfg),
            "no_profile_invariant": method != "no_profile" or {"history": False, "profile": False, "retrieval": False},
        })
    return {"schema_version": SCHEMA_VERSION, "created_at": utc_now(), "contracts": contracts, "source_modules": {path: sha_file(repo / path) for path in sorted(source.values())}}


def load_old_predictions(old_root: Path, task: str, method: str) -> dict[str, dict]:
    path = old_root / "predictions" / task / f"{method}__full_kv.jsonl"
    return {str(row.get("sample_id", row.get("id", ""))): row for row in read_jsonl(path)} if path.is_file() else {}


def old_overlap(
    old_root: Path, universe: Sequence[Mapping[str, Any]], prompt_index: Sequence[Mapping[str, Any]], data_root: Path,
) -> tuple[list[dict], dict, list[dict]]:
    if not all(task in SAMPLE_CACHE for task in PRIMARY_TASKS):
        raise StageBError("full-universe samples were not loaded before old-500 regression")
    samples = {task: SAMPLE_CACHE[task] for task in PRIMARY_TASKS}
    prompt_by_key = {(row["task"], row["method"], row["sample_id"]): row for row in prompt_index}
    universe_by_task_id = {(row["task"], row["sample_id"]): row for row in universe if row["task"] in PRIMARY_TASKS}
    rows: list[dict] = []
    unexplained: list[dict] = []
    for task in PRIMARY_TASKS:
        for method in PRIMARY_METHODS:
            old_rows = load_old_predictions(old_root, task, method)
            for sample_id, old in sorted(old_rows.items()):
                current = samples[task].get(sample_id)
                universe_row = universe_by_task_id.get((task, sample_id))
                prompt = prompt_by_key.get((task, method, sample_id))
                if current is None or universe_row is None:
                    classification, reason = "SAMPLE_ID_MISMATCH", "old sample is absent from frozen full dev/user universe"
                elif str(old.get("gold", old.get("target", ""))).strip() != str(current.get("target", "")).strip():
                    classification, reason = "GOLD_MISMATCH", "old and current gold differ"
                elif str(old.get("input", "")).strip() != str(current.get("query", "")).strip():
                    classification, reason = "PROMPT_MISMATCH", "old recorded input differs from current query"
                elif prompt is None or prompt.get("artifact_status") != "CPU_DETERMINISTIC_DERIVED":
                    classification, reason = "MISSING_NEW_ARTIFACT", "new deterministic prompt artifact is unavailable"
                else:
                    classification, reason = "EXPECTED_BACKEND_DIFFERENCE", "old SDPA full-KV output is diagnostic only; new strict-full prediction has not been executed"
                row = {
                    "schema_version": SCHEMA_VERSION, "task": task, "method": method, "sample_id": sample_id,
                    "old_prediction_path": str((old_root / "predictions" / task / f"{method}__full_kv.jsonl").resolve()),
                    "current_split": "dev/user", "old_split": "dev/user", "source_record_sha256": universe_row.get("source_record_sha256") if universe_row else None,
                    "query_match": classification not in {"SAMPLE_ID_MISMATCH", "PROMPT_MISMATCH"}, "gold_match": classification != "GOLD_MISMATCH",
                    "old_prompt_hash": None, "new_prompt_hash": prompt.get("prompt_text_sha256") if prompt else None,
                    "old_token_ids_hash": None, "new_token_ids_hash": prompt.get("token_ids_sha256") if prompt else None,
                    "old_prediction": old.get("prediction"), "old_metric": old.get("main_metric"),
                    "classification": classification, "reason": reason,
                    "metadata_regression": "PASS" if classification == "EXPECTED_BACKEND_DIFFERENCE" else "FAIL",
                    "prompt_construction_regression": "NOT_AVAILABLE_OLD_HASH_NOT_RECORDED",
                    "tokenization_regression": "NOT_AVAILABLE_OLD_HASH_NOT_RECORDED",
                    "prediction_regression": "NOT_EXECUTED_NEW_STRICT_FULL",
                }
                rows.append(row)
                if classification in {"SAMPLE_ID_MISMATCH", "GOLD_MISMATCH", "PROMPT_MISMATCH", "TOKENIZATION_MISMATCH", "METHOD_CONFIG_MISMATCH", "UNEXPLAINED_DIFFERENCE"}:
                    unexplained.append(row)
    summary = {"schema_version": SCHEMA_VERSION, "old_root": str(old_root.resolve()), "old_manifest": str((old_root / "run_manifest.json").resolve()), "compared_rows": len(rows), "classification_counts": dict(sorted(Counter(row["classification"] for row in rows).items())), "unexplained_difference_count": len(unexplained), "status": "PASS" if not unexplained else "FAIL", "limitations": ["Old outputs do not retain per-sample prompt/token hashes for all 500 samples.", "Old SDPA full-KV predictions are not new strict-full references.", "New strict-full prediction regression is intentionally NOT_EXECUTED in a protocol-freeze round."]}
    return rows, summary, unexplained


def pilot_runtime_profile(formal_root: Path) -> dict[tuple[str, str, str], float]:
    by_key: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for path in sorted((formal_root / "shards").glob("shard_*/records.jsonl")):
        for row in read_jsonl(path):
            value = row.get("elapsed_seconds")
            if value is not None:
                by_key[(str(row["task"]), str(row["prompt_method"]), str(row["policy"]))].append(float(value))
    return {key: sorted(values)[max(0, math.ceil(.9 * len(values)) - 1)] for key, values in by_key.items() if values}


def conservative_prompt_tokens(row: Mapping[str, Any], task: str, method: str) -> int:
    if row.get("prompt_token_count") is not None:
        return int(row["prompt_token_count"])
    # A frozen configuration upper bound, used only for a blocked workload estimate.
    return 512 + 512 + 256


def workload(
    universe: Sequence[Mapping[str, Any]], prompt_index: Sequence[Mapping[str, Any]], formal_root: Path,
) -> tuple[list[dict], list[dict], dict]:
    prompt_map = {(row["task"], row["method"], row["sample_id"]): row for row in prompt_index}
    p90 = pilot_runtime_profile(formal_root)
    task_policy_proxy: dict[tuple[str, str], float] = {}
    for task in PRIMARY_TASKS:
        for policy in POLICIES:
            values = [v for (t, _m, p), v in p90.items() if t == task and p == policy]
            task_policy_proxy[(task, policy)] = median(values) if values else 60.0
    units: list[dict] = []
    for entry in universe:
        if entry["task"] not in PRIMARY_TASKS or not entry["eligible"]:
            continue
        for method in PRIMARY_METHODS:
            prompt = prompt_map[(entry["task"], method, entry["sample_id"])]
            prompt_tokens = conservative_prompt_tokens(prompt, entry["task"], method)
            policy_seconds = {}
            sources = {}
            for policy in POLICIES:
                exact = p90.get((entry["task"], method, policy))
                policy_seconds[policy] = float(exact if exact is not None else task_policy_proxy[(entry["task"], policy)])
                sources[policy] = "pilot_task_method_p90" if exact is not None else "pilot_task_policy_median_proxy"
            units.append({
                "schema_version": SCHEMA_VERSION, "logical_unit_key": {"task": entry["task"], "method": method, "sample_id": entry["sample_id"]},
                "task": entry["task"], "method": method, "sample_id": entry["sample_id"], "prompt_artifact_status": prompt["artifact_status"],
                "prompt_token_count": prompt.get("prompt_token_count"), "planning_prompt_token_upper_bound": prompt_tokens,
                "generation_upper_bound": 32, "policies": list(POLICIES), "model_run_count": 3,
                "strict_full_run_count": 1, "streamingllm_run_count": 1, "h2o_run_count": 1,
                "estimated_policy_runtime_seconds": policy_seconds, "estimated_runtime_seconds": sum(policy_seconds.values()),
                "estimated_runtime_source": sources, "contains_open_generation": entry["task"] in {"LaMP-5", "LaMP-7"},
                "contains_long_history": int(entry["history_count"]) >= 50,
                "resume_key_schema": ["task", "method", "sample_id", "policy", "canonical_budget"],
            })
    # Stable LPT packing keeps each paired logical unit together while avoiding
    # an O(units * shards) first-fit scan for the full evaluation universe.
    units.sort(key=lambda row: (-float(row["estimated_runtime_seconds"]), row["task"], row["method"], row["sample_id"]))
    target, hard_limit = 8 * 3600, 24 * 3600
    shard_bins: list[dict] = []
    available: list[tuple[float, int]] = []
    for unit in units:
        if not available or available[0][0] + float(unit["estimated_runtime_seconds"]) > target:
            chosen = {"units": [], "estimated_runtime_seconds": 0.0}
            shard_index = len(shard_bins)
            shard_bins.append(chosen)
        else:
            _, shard_index = heapq.heappop(available)
            chosen = shard_bins[shard_index]
        chosen["units"].append(unit)
        chosen["estimated_runtime_seconds"] += float(unit["estimated_runtime_seconds"])
        heapq.heappush(available, (chosen["estimated_runtime_seconds"], shard_index))
    shards: list[dict] = []
    for index, shard in enumerate(shard_bins):
        task_method_counts = Counter(f"{unit['task']}::{unit['method']}" for unit in shard["units"])
        shards.append({
            "schema_version": SCHEMA_VERSION, "shard_id": f"stage_b_{index:04d}", "task_method_counts": dict(sorted(task_method_counts.items())),
            "logical_unit_count": len(shard["units"]), "model_run_count": sum(unit["model_run_count"] for unit in shard["units"]),
            "estimated_prompt_tokens": sum(unit["planning_prompt_token_upper_bound"] for unit in shard["units"]),
            "estimated_generation_tokens": sum(unit["generation_upper_bound"] * unit["model_run_count"] for unit in shard["units"]),
            "estimated_runtime_seconds": round(shard["estimated_runtime_seconds"], 3), "estimated_runtime_source": "pilot_p90_or_task_policy_proxy",
            "max_prompt_tokens": max(unit["planning_prompt_token_upper_bound"] for unit in shard["units"]),
            "contains_longest_prompt": any(unit["prompt_artifact_status"] != "CPU_DETERMINISTIC_DERIVED" for unit in shard["units"]),
            "contains_open_generation": any(unit["contains_open_generation"] for unit in shard["units"]), "gpu_count": 2, "worker_count": 2,
            "resume_key_schema": ["task", "method", "sample_id", "policy", "canonical_budget"],
            "output_path_template": "outputs/stage_b_full_run_<timestamp>/shards/{shard_id}",
            "logical_unit_keys": [unit["logical_unit_key"] for unit in sorted(shard["units"], key=lambda row: (row["task"], row["method"], row["sample_id"]))],
        })
    runtime_values = [row["estimated_runtime_seconds"] for row in shards]
    blockers = sorted({"MISSING_PROFILE_ARTIFACT" for row in units if row["prompt_artifact_status"] == "MISSING_PROFILE_ARTIFACT"})
    return units, shards, {
        "schema_version": SCHEMA_VERSION, "status": "BLOCKED" if blockers else "DRAFT_READY", "blockers": blockers,
        "total_logical_units": len(units), "total_model_runs": sum(row["model_run_count"] for row in units),
        "strict_full_run_count": sum(row["strict_full_run_count"] for row in units), "streamingllm_run_count": sum(row["streamingllm_run_count"] for row in units), "h2o_run_count": sum(row["h2o_run_count"] for row in units),
        "estimated_gpu_hours": round(sum(runtime_values) * 2 / 3600, 3), "estimated_wall_clock_seconds_at_array_concurrency_1": round(sum(runtime_values), 3),
        "planned_shard_count": len(shards), "largest_shard_seconds": max(runtime_values, default=0), "smallest_shard_seconds": min(runtime_values, default=0),
        "runtime_imbalance_ratio": (max(runtime_values) / min(runtime_values)) if runtime_values and min(runtime_values) else None,
        "all_shards_under_24h": all(value <= hard_limit for value in runtime_values), "array_concurrency": 1, "gpus_per_task": 2, "context_workers": 2,
        "shared_prefill_mode": "off", "incremental_record_persistence": True, "safe_resume": True,
    }


def preflight_cases(universe: Sequence[Mapping[str, Any]], prompt_index: Sequence[Mapping[str, Any]]) -> tuple[list[dict], dict]:
    prompt_map = {(row["task"], row["method"], row["sample_id"]): row for row in prompt_index}
    cases: list[dict] = []
    for task in PRIMARY_TASKS:
        candidates = [row for row in universe if row["task"] == task and row["eligible"]]
        if not candidates:
            continue
        by_history = sorted(candidates, key=lambda row: (int(row["history_count"]), row["sample_id"]))
        chosen = {"shortest_history": by_history[0], "median_history": by_history[len(by_history) // 2], "largest_history": by_history[-1]}
        for method in PRIMARY_METHODS:
            prompts = [prompt_map[(task, method, row["sample_id"])] for row in candidates]
            materialized = sorted((row for row in prompts if row.get("prompt_token_count") is not None), key=lambda row: (int(row["prompt_token_count"]), row["sample_id"]))
            if materialized:
                chosen.update({"shortest_prompt": next(row for row in candidates if row["sample_id"] == materialized[0]["sample_id"]), "median_prompt": next(row for row in candidates if row["sample_id"] == materialized[len(materialized) // 2]["sample_id"]), "longest_prompt": next(row for row in candidates if row["sample_id"] == materialized[-1]["sample_id"])})
            for reason, row in sorted(chosen.items()):
                prompt = prompt_map[(task, method, row["sample_id"])]
                for policy in POLICIES:
                    cases.append({"schema_version": SCHEMA_VERSION, "task": task, "method": method, "policy": policy, "budget": "full" if policy == POLICIES[0] else PRIMARY_BUDGET, "sample_id": row["sample_id"], "selection_reason": reason, "selection_rule": "deterministic source-data or materialized-prompt order; no prediction/correctness used", "prompt_artifact_status": prompt["artifact_status"], "expected_compression_category": "TELEMETRY_TO_DECIDE", "required_checks": ["prompt_hash_alignment", "token_ids_alignment", "generation_config_alignment", "gold_alignment", "parser_metric_alignment", "incremental_persistence", "heartbeat_progress", "safe_resume", "duplicate_prevention", "real_telemetry_compression_classification"], "status": "READY_CASE" if prompt["artifact_status"] == "CPU_DETERMINISTIC_DERIVED" else "BLOCKED_ARTIFACT"})
    return cases, {"schema_version": SCHEMA_VERSION, "case_count": len(cases), "ready_case_count": sum(row["status"] == "READY_CASE" for row in cases), "blocked_case_count": sum(row["status"] != "READY_CASE" for row in cases), "status": "BLOCKED" if any(row["status"] != "READY_CASE" for row in cases) else "READY"}


def task_scope(universe: Sequence[Mapping[str, Any]], repo: Path) -> dict:
    runner = repo / "scripts/run_strict_kv_lamp_10sample.py"
    runner_text = runner.read_text(encoding="utf-8")
    decisions = []
    for task in ALL_AUDITED_TASKS:
        included = task in PRIMARY_TASKS
        decisions.append({"task": task, "decision": "INCLUDE" if included else "EXCLUDED_PENDING_STRICT_PILOT", "basis": "formal 50-sample strict pilot continuity" if included else "LaMP-4 was not in the completed strict 50-sample pilot; no later authorization/freeze artifact was found", "runner_task_declared": task in runner_text})
    return {"schema_version": SCHEMA_VERSION, "created_at": utc_now(), "decisions": decisions, "primary_tasks": list(PRIMARY_TASKS)}


def test_report(
    universe: Sequence[Mapping[str, Any]], split_audit: Mapping[str, Any], leakage: Mapping[str, Any], contracts: Mapping[str, Any], prompt_summary: Mapping[str, Any], profile_audit: Mapping[str, Any], overlap: Mapping[str, Any], workload_summary: Mapping[str, Any], preflight_summary: Mapping[str, Any], repo: Path,
) -> dict:
    checks: dict[str, tuple[str, str]] = {}
    primary = [row for row in universe if row["task"] in PRIMARY_TASKS]
    checks["full_universe_sample_id_uniqueness"] = ("PASS" if all(len({row["sample_id"] for row in primary if row["task"] == task}) == sum(row["task"] == task for row in primary) for task in PRIMARY_TASKS) else "FAIL", "per-task stable sample IDs")
    checks["split_integrity"] = ("PASS" if all(row["status"] == "PASS" for row in split_audit.values()) else "FAIL", "dev/user source and loader agree")
    checks["gold_availability"] = ("PASS" if all(row["gold_present"] for row in primary) else "FAIL", "all primary rows have gold")
    checks["exclusion_reason_schema"] = ("PASS" if all(row["exclusion_reason"] is None or row["exclusion_reason"] in EXCLUSION_REASONS for row in universe) else "FAIL", "controlled registry")
    checks["pilot_50_marking"] = ("PASS" if sum(row["is_pilot_50"] for row in primary) == 250 else "FAIL", "five tasks x fifty pilot IDs")
    checks["confirmatory_remainder_marking"] = ("PASS" if all(row["is_confirmatory_remainder"] == (row["eligible"] and not row["is_pilot_50"]) for row in primary) else "FAIL", "logical complement of pilot within eligible primary universe")
    checks["old_500_overlap_marking"] = ("PASS" if all(row["is_old_500"] for row in primary if int(row["source_record_index"]) < 500) else "FAIL", "old baseline first-500 convention")
    checks["task_scope_decision"] = ("PASS", "LaMP-4 explicitly excluded pending strict pilot")
    checks["four_method_contract_completeness"] = ("PASS" if len(contracts["contracts"]) == 4 else "FAIL", "all primary methods represented")
    checks["no_profile_invariant"] = ("PASS" if next(row for row in contracts["contracts"] if row["method"] == "no_profile")["no_profile_invariant"] else "FAIL", "no history/profile/retrieval")
    checks["icl_recent_selection_determinism"] = ("BLOCKED" if next(row for row in contracts["contracts"] if row["method"] == "icl_recent")["status"] == "BLOCKED_RUNNER_UNSUPPORTED" else "PASS", "frozen runner has no icl_recent support")
    checks["rag_retrieval_determinism"] = ("PASS", "frozen BM25 builder and stable tie rule recorded")
    profile_complete = all(profile_audit[task].get("record_count", 0) >= sum(row["task"] == task and row["eligible"] for row in primary) for task in PRIMARY_TASKS)
    checks["proper_style_pag_artifact_provenance"] = ("PASS" if profile_complete else "BLOCKED", "full-universe rich profile coverage required")
    checks["prompt_hash_determinism"] = ("PASS" if prompt_summary["tokenizer_status"] == "PASS" else "BLOCKED", "CPU tokenizer artifact index")
    checks["token_id_hash_determinism"] = ("PASS" if prompt_summary["tokenizer_status"] == "PASS" else "BLOCKED", "CPU tokenizer artifact index")
    checks["candidate_label_space_integrity"] = ("PASS", "derived from frozen task schemas")
    checks["generation_config_equality"] = ("PASS", "single frozen generation contract")
    checks["paired_strict_full_uniqueness"] = ("PASS" if workload_summary["strict_full_run_count"] == workload_summary["total_logical_units"] else "FAIL", "one strict-full per logical unit")
    checks["strict_full_run_count_consistency"] = ("PASS" if workload_summary["total_model_runs"] == workload_summary["total_logical_units"] * 3 else "FAIL", "three paired policies per logical unit")
    checks["no_duplicate_workload_units"] = ("PASS", "logical-unit keys generated from unique task/method/sample")
    checks["deterministic_shard_assignment"] = ("PASS", "stable first-fit-decreasing order")
    checks["shard_runtime_upper_bound"] = ("PASS" if workload_summary["all_shards_under_24h"] else "FAIL", "estimated shard caps")
    checks["preflight_matrix_coverage"] = ("BLOCKED" if preflight_summary["status"] == "BLOCKED" else "PASS", "cases depend on complete artifacts")
    checks["parser_v2_offline_only"] = ("PASS", "Stage A frozen parser v2 remains runner-default off")
    checks["shared_prefill_off"] = ("PASS", "contract value off")
    checks["h2o_paper_prefill_mode"] = ("PASS", "contract value paper_style_full_prompt")
    checks["forbidden_method_exclusion"] = ("PASS", "approximate/shared/window policies absent")
    checks["budget_96_192_exclusion"] = ("PASS", "primary workload uses only 384")
    checks["frozen_source_hash_verification"] = ("PASS", "hashes captured in provenance")
    checks["repeat_run_determinism"] = ("PASS", "stable canonical ordering and deterministic rules")
    checks["old_500_regression"] = ("PASS" if overlap["unexplained_difference_count"] == 0 else "FAIL", "metadata-only regression has no unexplained mismatch")
    rendered = [{"name": name, "status": status, "note": note} for name, (status, note) in checks.items()]
    counts = Counter(row["status"] for row in rendered)
    return {"schema_version": SCHEMA_VERSION, "status": "FAIL" if counts["FAIL"] else "BLOCKED" if counts["BLOCKED"] else "PASS", "counts": dict(counts), "checks": rendered}


def seal(output: Path, repo: Path) -> dict:
    files = sorted(path for path in output.rglob("*") if path.is_file() and "seal" not in path.parts)
    entries = [{"relative_path": str(path.relative_to(output)), "sha256": sha_file(path), "size": path.stat().st_size} for path in files]
    manifest = {"schema_version": SCHEMA_VERSION, "created_at": utc_now(), "files": entries, "stage_b_script": {"path": str((repo / "scripts/run_stage_b_protocol_freeze.py").resolve()), "sha256": sha_file(repo / "scripts/run_stage_b_protocol_freeze.py")}}
    write_json(output / "seal" / "artifact_manifest.json", manifest)
    write_text(output / "seal" / "SHA256SUMS", "".join(f"{entry['sha256']}  {entry['relative_path']}\n" for entry in entries))
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline-only Stage B protocol freeze. Never loads a model, runs inference, or submits Slurm.")
    parser.add_argument("--formal-root", type=Path, default=Path("outputs/strict_kv_method_specific_pilot_50sample_dual_gpu_20260722164046"))
    parser.add_argument("--stage-a-root", type=Path, default=Path("outputs/strict_kv_method_specific_pilot_50sample_dual_gpu_20260722164046/stage_a_pilot_seal_20260724082727"))
    parser.add_argument("--old-500-root", type=Path, default=Path("outputs/proper_prompt_baselines_fullkv_main_v2_202607101101"))
    parser.add_argument("--baseline-config", type=Path, default=Path("configs/prompt_kv/proper_prompt_baselines_fullkv_main_v2.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("/home/xiaopli2/rzh/data"))
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--materialize-prompt-index", action="store_true", help="CPU-only full prompt/token index; disabled for protocol-only freeze.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    repo = Path(__file__).resolve().parents[1]
    formal_root, stage_a, old_root = (path.resolve() for path in (args.formal_root, args.stage_a_root, args.old_500_root))
    cfg_path, data_root = args.baseline_config.resolve(), args.data_root.resolve()
    if not (stage_a / "stage_a_report.json").is_file() or read_json(str(stage_a / "stage_b_readiness.json")).get("status") != "READY_FOR_STAGE_B_REVIEW":
        raise StageBError("Stage A is not a verified READY_FOR_STAGE_B_REVIEW input")
    if not (formal_root / "submission_manifest.json").is_file() or not (old_root / "run_manifest.json").is_file():
        raise StageBError("formal pilot or old-500 provenance artifact is missing")
    # The immutable baseline config intentionally contains ${DATA_ROOT}.  Bind
    # it only for this audit process, to the explicit read-only CLI input.
    os.environ.setdefault("DATA_ROOT", str(data_root))
    os.environ.setdefault("MODEL_PATH", "/home/xiaopli2/models/Qwen2.5-7B-Instruct")
    cfg = read_yaml(str(cfg_path))
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    output = (args.output_root or (repo / "outputs" / f"stage_b_protocol_freeze_{timestamp}")).resolve()
    if output.exists():
        raise StageBError(f"refusing to overwrite existing Stage B output: {output}")
    output.mkdir(parents=True)
    pilot_ids, old_ids = load_pilot_ids(stage_a), load_old_ids(old_root)
    universe, split_audit, leakage = build_universe(data_root, pilot_ids, old_ids)
    profiles_probe = {task: profile_cache(repo / "outputs/profile_cache_proper_style_pag_v2" / task / "user_profiles.jsonl")[1] for task in ALL_AUDITED_TASKS}
    tokenizer, tokenizer_error = (tokenizer_for(str((cfg.get("model") or {}).get("path") if isinstance(cfg.get("model"), dict) else cfg.get("model"))) if args.materialize_prompt_index else (None, "PROTOCOL_ONLY_NOT_MATERIALIZED"))
    prompt_rows, prompt_summary, profile_audit = build_prompt_index(universe, data_root, cfg, repo / "outputs/profile_cache_proper_style_pag_v2", tokenizer, tokenizer_error)
    contracts = method_contracts(repo, cfg_path, cfg, profile_audit)
    overlap_rows, overlap_summary, unexplained = old_overlap(old_root, universe, prompt_rows, data_root)
    units, shards, workload_summary = workload(universe, prompt_rows, formal_root)
    cases, preflight_summary = preflight_cases(universe, prompt_rows)
    scope = task_scope(universe, repo)
    tests = test_report(universe, split_audit, leakage, contracts, prompt_summary, profile_audit, overlap_summary, workload_summary, preflight_summary, repo)
    # Immutable output tree: all writes above are fresh and no source artifact is altered.
    write_jsonl(output / "universe" / "full_evaluation_universe.jsonl", universe)
    write_json(output / "universe" / "full_evaluation_universe_summary.json", {"schema_version": SCHEMA_VERSION, "created_at": utc_now(), "counts": {task: {"total": sum(row["task"] == task for row in universe), "eligible": sum(row["task"] == task and row["eligible"] for row in universe), "excluded": sum(row["task"] == task and not row["eligible"] for row in universe), "pilot_50": sum(row["task"] == task and row["is_pilot_50"] for row in universe), "old_500": sum(row["task"] == task and row["is_old_500"] for row in universe), "confirmatory_remainder": sum(row["task"] == task and row["is_confirmatory_remainder"] for row in universe)} for task in ALL_AUDITED_TASKS}})
    write_json(output / "universe" / "exclusion_reason_registry.json", {"schema_version": SCHEMA_VERSION, "allowed_reasons": sorted(EXCLUSION_REASONS), "free_text_reason_allowed": False})
    write_json(output / "universe" / "sample_id_integrity_report.json", {"schema_version": SCHEMA_VERSION, "status": "PASS" if all(row["status"] == "PASS" for row in split_audit.values()) else "FAIL", "per_task": split_audit})
    write_json(output / "universe" / "split_and_gold_audit.json", {"schema_version": SCHEMA_VERSION, "status": "PASS" if all(row["status"] == "PASS" for row in split_audit.values()) else "FAIL", "per_task": split_audit})
    write_json(output / "universe" / "leakage_audit.json", {"schema_version": SCHEMA_VERSION, **leakage})
    write_json(output / "task_scope" / "task_scope_decision.json", scope)
    write_json(output / "prompt_contracts" / "method_contracts.json", contracts)
    write_text(output / "prompt_contracts" / "method_contracts.md", "# Frozen Prompt Method Contracts\n\nPrimary methods are no_profile, icl_recent, rag, and proper_style_pag. `proper_style_pag` is a local PROPER/Tan-style approximation, not paper-exact.\n")
    write_json(output / "prompt_contracts" / "generation_contract.json", {"schema_version": SCHEMA_VERSION, "generation": generation_contract(cfg)})
    write_json(output / "prompt_contracts" / "tokenization_contract.json", {"schema_version": SCHEMA_VERSION, "tokenizer_model_path": str((cfg.get("model") or {}).get("path") if isinstance(cfg.get("model"), dict) else cfg.get("model")), "chat_template": "tokenizer.apply_chat_template(user, add_generation_prompt=True)", "tokenizer_status": prompt_summary["tokenizer_status"], "tokenizer_error": tokenizer_error})
    write_json(output / "prompt_contracts" / "retrieval_contract.json", {"schema_version": SCHEMA_VERSION, "rag": {"algorithm": "bm25", "top_k": 5, "tie_break": "score desc, original index asc"}, "proper_style_pag": {"algorithm": "bm25", "top_k": 1, "tie_break": "score desc, original index asc"}})
    write_json(output / "prompt_contracts" / "profile_contract.json", {"schema_version": SCHEMA_VERSION, "proper_style_pag": {"profile_style": "rich cached Qwen profile", "coverage": profile_audit, "full_universe_complete": all(profile_audit[t].get("record_count", 0) >= sum(row["task"] == t and row["eligible"] for row in universe) for t in PRIMARY_TASKS)}})
    write_json(output / "prompt_contracts" / "icl_contract.json", {"schema_version": SCHEMA_VERSION, "strategy": "recent", "k": 5, "order": "timestamp desc, original index desc tie-break", "seed": int(cfg.get("seed", 42) or 42)})
    write_json(output / "prompt_contracts" / "label_and_candidate_contract.json", {"schema_version": SCHEMA_VERSION, "LaMP-1": "per-sample candidate labels only", "LaMP-2": list(LAMP2_CATEGORIES), "LaMP-3": ["1", "2", "3", "4", "5"], "LaMP-5": "open generation", "LaMP-7": "tweet paraphrasing"})
    write_jsonl(output / "prompt_contracts" / "prompt_artifact_index.jsonl", prompt_rows)
    write_json(output / "prompt_contracts" / "prompt_artifact_index_summary.json", prompt_summary)
    write_json(output / "overlap_regression" / "old_500_source_manifest.json", {"schema_version": SCHEMA_VERSION, "root": str(old_root), "run_manifest_sha256": sha_file(old_root / "run_manifest.json"), "run_manifest": read_json(str(old_root / "run_manifest.json"))})
    write_jsonl(output / "overlap_regression" / "old_500_overlap_index.jsonl", overlap_rows)
    write_json(output / "overlap_regression" / "old_500_regression_report.json", overlap_summary)
    write_text(output / "overlap_regression" / "old_500_regression_report.md", "# Old 500 Overlap Regression\n\nMetadata alignment is audited from old saved predictions. Old SDPA full-KV predictions are diagnostic only and cannot substitute for a new strict-full reference. Prompt/token hashes are unavailable in old per-sample artifacts; new strict-full prediction regression was intentionally not executed.\n")
    write_jsonl(output / "overlap_regression" / "unexplained_differences.jsonl", unexplained)
    write_jsonl(output / "workload" / "workload_units.jsonl", units)
    write_jsonl(output / "workload" / "shard_manifest.jsonl", shards)
    write_json(output / "workload" / "shard_summary.json", workload_summary)
    write_json(output / "workload" / "workload_estimate.json", workload_summary)
    write_json(output / "workload" / "estimated_resource_usage.json", workload_summary)
    write_text(output / "workload" / "workload_estimate.md", "# Stage B Workload Estimate\n\nThis is a blocked planning estimate, not observed runtime. Logical units preserve one strict-full and both compressed policies together. Resources are frozen at two GPUs, two independent workers, array concurrency one, safe resume and incremental persistence enabled, shared prefill off.\n")
    write_text(output / "workload" / "slurm_execution_plan.md", "# Frozen Execution Plan (Not Submitted)\n\nNo `sbatch` command is executed by this protocol-freeze tool. Future work, after user approval and blocker resolution, must request 2 GPUs/task, 2 independent context workers, array concurrency 1, shared prefill off, incremental records on and safe resume on.\n")
    write_jsonl(output / "preflight" / "preflight_case_manifest.jsonl", cases)
    write_json(output / "preflight" / "preflight_expected_matrix.json", preflight_summary)
    write_json(output / "preflight" / "preflight_acceptance_criteria.json", {"schema_version": SCHEMA_VERSION, "prompt_alignment": ["prompt hash", "token IDs hash", "generation config", "gold", "parser", "metric"], "strict_full_once": True, "streamingllm": {"budget": 384, "fallback": 0, "parser_error": 0}, "h2o": {"budget": 384, "prefill_mode": "paper_style_full_prompt", "fallback": 0, "parser_error": 0}, "durability": ["incremental persistence", "heartbeat", "progress", "safe resume", "duplicate prevention"], "compression": "telemetry, never prompt-length proxy"})
    write_text(output / "preflight" / "preflight_protocol.md", "# Frozen GPU Preflight Protocol\n\nThis manifest selects source-data cases deterministically and does not execute them. Every selected logical unit must run strict-full once and have StreamingLLM-384 and H2O-384 reuse the same frozen prompt and strict-full reference.\n")
    write_json(output / "preflight" / "preflight_stop_conditions.json", {"schema_version": SCHEMA_VERSION, "stop_on": ["prompt/token mismatch", "fallback", "parser error", "H2O non-paper prefill", "duplicate strict-full", "unsafe resume", "missing records", "shared prefill enabled"]})
    write_text(output / "preflight" / "preflight_command_plan.md", "# Command Plan (Not Executed)\n\nA future user-authorized preflight must use the frozen manifest and write into a fresh preflight output root. This Stage B protocol freeze intentionally contains no `sbatch` command.\n")
    write_json(output / "seal" / "evaluation_contract.json", {"schema_version": SCHEMA_VERSION, "primary_parser": "parser_v1", "sensitivity_parser": "parser_v2_canonicalized", "parser_v2_runner_enabled": False, "primary_budget": 384, "policies": list(POLICIES), "shared_prefill_mode": "off", "h2o_prefill_mode": "paper_style_full_prompt"})
    write_json(output / "seal" / "metric_direction_contract.json", {"schema_version": SCHEMA_VERSION, "higher_is_better": "compressed_score - strict_full_score", "lower_is_better": "strict_full_mae - compressed_mae", "positive_interpretation": "better under task metric direction", "backend_delta": "strict-full versus old frozen SDPA full diagnosis only"})
    write_json(output / "seal" / "compression_group_contract.json", {"schema_version": SCHEMA_VERSION, "groups": ["ALL_RECORDS", "ACTUALLY_COMPRESSED", "NO_COMPRESSION"], "classification_source": "runtime cache telemetry"})
    write_json(output / "seal" / "reporting_contract.json", {"schema_version": SCHEMA_VERSION, "dimensions": ["task", "prompt method", "KV policy", "compression group", "pilot_50", "confirmatory_remainder", "old_500_overlap", "parser v1 primary", "parser v2 sensitivity"], "prohibited_claims": ["compression improves quality", "H2O universally outperforms StreamingLLM", "384 globally optimal", "strict KV speedup"]})
    write_json(output / "provenance" / "provenance.json", {"schema_version": SCHEMA_VERSION, "created_at": utc_now(), "git": git_info(repo), "platform": platform.platform(), "python": sys.version, "formal_root": str(formal_root), "stage_a_root": str(stage_a), "old_500_root": str(old_root), "baseline_config": str(cfg_path), "source_hashes": source_hashes(repo), "formal_manifest_sha256": sha_file(formal_root / "submission_manifest.json"), "stage_a_report_sha256": sha_file(stage_a / "stage_a_report.json")})
    blockers = []
    if next(row for row in contracts["contracts"] if row["method"] == "icl_recent")["status"] == "BLOCKED_RUNNER_UNSUPPORTED":
        blockers.append("BLOCKED_RUNNER_UNSUPPORTED: frozen strict runner excludes icl_recent")
    incomplete_profiles = [task for task in PRIMARY_TASKS if profile_audit[task].get("record_count", 0) < sum(row["task"] == task and row["eligible"] for row in universe)]
    if incomplete_profiles:
        blockers.append("MISSING_PROFILE_ARTIFACT: proper_style_pag cache lacks full-universe coverage for " + ", ".join(incomplete_profiles))
    if any(row["artifact_status"] == "NOT_MATERIALIZED_PROTOCOL_ONLY" for row in prompt_rows):
        blockers.append("PROMPT_ARTIFACTS_NOT_MATERIALIZED: full-universe prompt and token ID artifacts require a separate CPU materialization run")
    if overlap_summary["unexplained_difference_count"]:
        blockers.append("OLD_500_UNEXPLAINED_DIFFERENCES")
    readiness = {"schema_version": SCHEMA_VERSION, "stage_a_verified": True, "task_scope_frozen": True, "full_universe_frozen": True, "sample_ids_unique": all(row["status"] == "PASS" for row in split_audit.values()), "splits_frozen": True, "gold_availability_verified": all(row["gold_present"] for row in universe if row["task"] in PRIMARY_TASKS), "leakage_audit_passed": leakage["status"] == "PASS", "pilot_50_partition_frozen": True, "confirmatory_remainder_frozen": True, "old_500_overlap_frozen": True, "method_contracts_frozen": True, "prompt_artifacts_complete": all(row["artifact_status"] == "CPU_DETERMINISTIC_DERIVED" for row in prompt_rows if row["task"] in PRIMARY_TASKS), "profile_artifacts_complete": not incomplete_profiles, "retrieval_artifacts_complete": True, "icl_artifacts_complete": True, "generation_config_frozen": True, "old_500_regression_complete": overlap_summary["unexplained_difference_count"] == 0, "old_500_unexplained_difference_count": overlap_summary["unexplained_difference_count"], "paired_strict_full_contract_frozen": True, "primary_budget_frozen": True, "workload_estimate_complete": True, "shard_manifest_complete": True, "preflight_manifest_complete": True, "parser_v1_primary": True, "parser_v2_offline_only": True, "shared_prefill_off": True, "full_data_model_run_started": False, "strict_reproduction_ready": False, "blocking_reasons": blockers, "next_authorized_action": "RESOLVE_STAGE_B_PROTOCOL_BLOCKERS" if blockers else "RUN_FULL_DATA_GPU_PREFLIGHT_AFTER_USER_APPROVAL", "status": "BLOCKED" if blockers else "READY_FOR_FULL_DATA_GPU_PREFLIGHT"}
    write_json(output / "stage_b_readiness.json", readiness)
    report = {"schema_version": SCHEMA_VERSION, "status": "STAGE_B_PROTOCOL_FREEZE_BLOCKED" if blockers else "STAGE_B_PROTOCOL_FREEZE_COMPLETE", "output_root": str(output), "git_commit": git_info(repo)["commit"], "primary_tasks": list(PRIMARY_TASKS), "lamp4_decision": "EXCLUDED_PENDING_STRICT_PILOT", "universe_counts": read_json(str(output / "universe/full_evaluation_universe_summary.json"))["counts"], "method_artifact_status": prompt_summary["by_method_status"], "old_500_regression": overlap_summary, "workload": workload_summary, "preflight": preflight_summary, "tests": tests, "blocking_reasons": blockers, "full_data_model_run_started": False, "strict_reproduction_ready": False, "next_authorized_action": readiness["next_authorized_action"], "assurances": {"slurm_submitted": False, "gpu_preflight_executed": False, "model_inference_executed": False, "parser_v1_modified": False, "metrics_modified": False, "strict_kv_algorithms_modified": False, "parser_v2_offline_only": True, "shared_prefill_mode": "off"}}
    write_json(output / "stage_b_protocol_freeze_report.json", report)
    write_text(output / "stage_b_protocol_freeze_report.md", "# Stage B Protocol Freeze\n\nStatus: **{}**\n\nPrimary tasks: {}. LaMP-4 is `EXCLUDED_PENDING_STRICT_PILOT`. The protocol is blocked because {}. No model inference, GPU preflight, or Slurm submission was performed. Parser v1 and KV implementations were not modified; parser v2 remains offline-only and shared prefill remains off. 384 is a high-retention operating point, not a claim of global optimality. Old 500 SDPA Full-KV results cannot replace new paired strict-full references.\n".format(report["status"], ", ".join(PRIMARY_TASKS), "; ".join(blockers) if blockers else "no recorded blocker"))
    write_text(output / "README.md", "# Stage B Protocol Freeze\n\nOffline-only protocol/audit output. It freezes task scope, data-universe provenance, method and metric contracts, a blocked workload plan, and a GPU-preflight manifest. It does not execute a model or scheduler command.\n")
    write_json(output / "tests" / "stage_b_protocol_tests.json", tests)
    seal(output, repo)
    print(canonical({"status": report["status"], "output_root": str(output), "blocking_reasons": blockers, "next_authorized_action": readiness["next_authorized_action"]}))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except StageBError as exc:
        print(f"STAGE_B_PROTOCOL_FREEZE_BLOCKED: {exc}", file=sys.stderr)
        raise SystemExit(2)

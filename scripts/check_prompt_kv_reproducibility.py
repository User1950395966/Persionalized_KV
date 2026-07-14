"""Check reproducibility artifacts for prompt baseline x KV experiments."""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from typing import List, Tuple


REQUIRED_KV = {"full_kv", "window_kv", "streamingllm_approx", "h2o_shared"}
COMPRESSED_KV = {"window_kv", "streamingllm_approx", "h2o_shared"}
DEFAULT_AUDIT_DIR = "outputs/data_audit/lamp_schema_audit_202607061803"


def _read_jsonl(path: str) -> List[dict]:
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _read_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _read_csv(path: str) -> List[dict]:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _read_lamp2_variant(audit_dir: str) -> str | None:
    path = os.path.join(audit_dir, "lamp2_variant_audit.json")
    if not os.path.exists(path):
        return None
    try:
        return _read_json(path).get("lamp2_variant_detection", {}).get("detected_variant")
    except Exception:
        return None


def _as_float(value):
    if value in (None, ""):
        return None
    try:
        return float(value)
    except Exception:
        return None


def _prompt_debug_rows(debug_dir: str) -> List[dict]:
    rows: List[dict] = []
    for name in ("icl_examples.jsonl", "rag_examples.jsonl", "pag_examples.jsonl"):
        rows.extend(_read_jsonl(os.path.join(debug_dir, name)))
    return rows


def _task_dirs(root: str) -> List[str]:
    out = []
    for name in os.listdir(root) if os.path.isdir(root) else []:
        path = os.path.join(root, name)
        if os.path.isdir(path) and name.startswith("LaMP-"):
            out.append(path)
    return sorted(out)


def _add(results: List[Tuple[str, str]], level: str, message: str) -> None:
    results.append((level, message))


def _ids_subset(rows: List[dict], selected_key: str) -> Tuple[bool, str]:
    for row in rows[:100]:
        selected = set(map(str, row.get(selected_key, []) or []))
        candidates = set(map(str, row.get("history_candidate_ids", []) or []))
        if selected and candidates and not selected.issubset(candidates):
            return False, f"sample {row.get('sample_id')} selected ids are outside current user history"
    return True, "selected ids are subsets of current user history"


def _no_gold_marker(rows: List[dict]) -> Tuple[bool, str]:
    for row in rows[:100]:
        prompt = str(row.get("prompt", "")).lower()
        if "\ngold:" in prompt or "\ntarget:" in prompt or "gold label" in prompt:
            return False, f"sample {row.get('sample_id')} prompt contains explicit gold/target marker"
    return True, "no explicit gold/target marker found in prompts"


def _debug_kv_rows(root: str, task_dir: str) -> List[dict]:
    paths = [
        os.path.join(task_dir, "debug_kv", "debug_kv_retention.jsonl"),
        os.path.join(root, "debug_kv", "debug_kv_retention.jsonl"),
    ]
    for path in paths:
        rows = _read_jsonl(path)
        if rows:
            return rows
    return []


def _status_counts(rows: List[dict]) -> Counter:
    return Counter(str(r.get("compression_status", "")) for r in rows)


def _latest_status(pattern: str, filename: str) -> tuple[str | None, str | None]:
    paths = sorted([p for p in __import__("glob").glob(pattern) if os.path.isdir(p)])
    for root in reversed(paths):
        path = os.path.join(root, filename)
        if os.path.exists(path):
            try:
                return _read_json(path).get("status"), root
            except Exception:
                return None, root
    return None, None


def _check_fullkv_prompt_baseline(root: str, audit_dir: str, lamp2_variant: str | None) -> Tuple[str, List[Tuple[str, str]]]:
    results: List[Tuple[str, str]] = []
    metrics_path = os.path.join(root, "metrics.csv")
    rows = _read_csv(metrics_path)
    if not rows:
        return "FAIL", [("FAIL", "missing or empty root metrics.csv")]
    _add(results, "PASS", "root metrics.csv present")

    required_tasks = {"LaMP-1", "LaMP-2", "LaMP-3", "LaMP-4", "LaMP-5", "LaMP-7"}
    tasks = {r.get("task") for r in rows}
    missing_tasks = required_tasks - tasks
    if missing_tasks:
        _add(results, "FAIL", f"main run missing tasks {sorted(missing_tasks)}")
    else:
        _add(results, "PASS", "main run contains LaMP-1/2/3/4/5/7")

    kvs = {r.get("kv_method") for r in rows}
    if kvs == {"full_kv"}:
        _add(results, "PASS", "main run uses full_kv only")
    else:
        _add(results, "FAIL", f"main run must use only full_kv, found {sorted(kvs)}")

    methods = {r.get("prompt_method") for r in rows}
    required_methods = {"no_profile", "icl_recent", "rag", "pag"}
    if required_methods.issubset(methods):
        _add(results, "PASS", "main run contains no_profile/ICL/RAG/PAG")
    else:
        _add(results, "FAIL", f"main run missing prompt methods {sorted(required_methods - methods)}")
    if "pag_rag" in methods:
        _add(results, "FAIL", "main run must not include pag_rag")
    else:
        _add(results, "PASS", "main run excludes pag_rag")

    required_combos = {(task, method) for task in required_tasks for method in required_methods}
    observed_combos = {(r.get("task"), r.get("prompt_method")) for r in rows}
    missing_combos = sorted(required_combos - observed_combos)
    if missing_combos:
        _add(results, "FAIL", f"main run missing task/method rows {missing_combos[:10]}")
    else:
        _add(results, "PASS", "main run has complete task x method matrix")

    compressed_kv = {"window_kv", "streamingllm_approx", "h2o_shared"}
    if kvs & compressed_kv:
        _add(results, "FAIL", f"main run includes compressed KV methods {sorted(kvs & compressed_kv)}")
    else:
        _add(results, "PASS", "main run does not include window_kv/streamingllm_approx/h2o_shared")

    table_path = os.path.join(root, "proper_style_prompt_baseline_table.md")
    if os.path.exists(table_path):
        table_text = open(table_path, "r", encoding="utf-8").read()
        _add(results, "PASS", "proper_style_prompt_baseline_table.md generated")
        if "LaMP-2: Local Article/News Category Classification" in table_text and "LaMP-2M: Personalized Movie Tagging" not in table_text:
            _add(results, "PASS", "LaMP-2 is labeled as local article/news category variant")
        else:
            _add(results, "FAIL", "LaMP-2 table naming is incorrect")
    else:
        _add(results, "FAIL", "missing proper_style_prompt_baseline_table.md")

    preflight_path = os.path.join(root, "preflight_check.json")
    if os.path.exists(preflight_path) and _read_json(preflight_path).get("status") == "PASS":
        _add(results, "PASS", "preflight_check.json PASS")
    else:
        _add(results, "FAIL", "preflight_check.json missing or not PASS")

    sg_status, sg_dir = _latest_status("outputs/data_audit/lamp1_history_format_safeguard_*", "lamp1_history_format_safeguard.json")
    if sg_status == "PASS":
        _add(results, "PASS", f"LaMP-1 safeguard PASS ({sg_dir})")
    else:
        _add(results, "FAIL", "LaMP-1 safeguard missing or not PASS")

    if lamp2_variant == "article_or_news_category":
        _add(results, "PASS", "audit marks LaMP-2 as local article/news category variant")
    else:
        _add(results, "FAIL", f"LaMP-2 audit variant unexpected: {lamp2_variant}")

    profile_check = os.path.join(root, "profile_cache_check.json")
    if os.path.exists(profile_check):
        obj = _read_json(profile_check)
        bad = [task for task, row in obj.items() if not row.get("all_required_fields_present") or not row.get("profile_prompt_task_specific") or row.get("empty_profile_count", 0) > 0]
        if bad:
            _add(results, "FAIL", f"profile_cache_check has bad task entries {bad}")
        else:
            _add(results, "PASS", "profile_cache_check.json validates profile fields for all tasks")
    else:
        _add(results, "FAIL", "missing profile_cache_check.json")

    manifest_path = os.path.join(root, "run_manifest.json")
    if os.path.exists(manifest_path):
        manifest = _read_json(manifest_path)
        _add(results, "PASS", "run_manifest.json present")
        required_keys = [
            "timestamp", "config_path", "output_dir", "task_list", "method_list", "model_path",
            "kv_mode", "sample_limit", "slurm_job_ids", "status_per_task_method",
            "metric_files", "prediction_files", "debug_prompt_files", "check_report_path",
        ]
        missing = [k for k in required_keys if k not in manifest]
        if missing:
            _add(results, "FAIL", f"run_manifest.json missing keys {missing}")
        else:
            _add(results, "PASS", "run_manifest.json records config, Slurm, output, and artifact paths")
        missing_artifacts = []
        for group in ("metric_files", "prediction_files", "debug_prompt_files"):
            for key, fpath in (manifest.get(group) or {}).items():
                if fpath and not os.path.exists(fpath):
                    missing_artifacts.append(f"{group}:{key}:{fpath}")
        if missing_artifacts:
            _add(results, "FAIL", f"manifest records missing artifact paths {missing_artifacts[:5]}")
        else:
            _add(results, "PASS", "manifest artifact paths exist")
        if manifest.get("slurm_job_ids"):
            _add(results, "PASS", "manifest records Slurm job id")
        else:
            _add(results, "WARN", "manifest does not record Slurm job id; likely local/manual check")
    else:
        if "proper_prompt_baselines_fullkv_main" in os.path.basename(root):
            _add(results, "FAIL", "missing run_manifest.json")
        else:
            _add(results, "WARN", "missing run_manifest.json; required for fullkv main but optional for older sanity outputs")

    by_task = {}
    for row in rows:
        by_task.setdefault(row.get("task"), []).append(row)
    for task, task_rows in by_task.items():
        no = next((r for r in task_rows if r.get("prompt_method") == "no_profile"), None)
        base = _as_float(no.get("main_score")) if no else None
        for row in task_rows:
            gain = _as_float(row.get("personalization_gain"))
            score = _as_float(row.get("main_score"))
            if row.get("prompt_method") == "no_profile" and gain not in (0.0, None):
                _add(results, "FAIL", f"{task}: no_profile personalization_gain should be 0")
            if task == "LaMP-3":
                if row.get("main_metric") != "mae" or row.get("metric_direction") != "lower_is_better":
                    _add(results, "FAIL", "LaMP-3 rows must use main_metric=mae and lower_is_better")
                elif base is not None and score is not None and gain is not None and abs(gain - (base - score)) > 1e-3:
                    _add(results, "FAIL", f"LaMP-3 gain formula is wrong for {row.get('prompt_method')}")
            elif base is not None and score is not None and gain is not None and abs(gain - (score - base)) > 1e-3:
                _add(results, "FAIL", f"{task}: gain formula is wrong for {row.get('prompt_method')}")
    if not any(level == "FAIL" and "gain" in msg for level, msg in results):
        _add(results, "PASS", "personalization_gain uses no_profile reference with correct metric direction")
    if all(r.get("main_metric") == "mae" and r.get("metric_direction") == "lower_is_better" for r in by_task.get("LaMP-3", [])):
        _add(results, "PASS", "LaMP-3 metric_direction is lower_is_better")

    debug_root = os.path.join(root, "debug_prompts")
    if not os.path.isdir(debug_root):
        _add(results, "FAIL", "missing debug_prompts directory")
    else:
        _add(results, "PASS", "debug_prompts directory exists")
        leak_count = 0
        next_tweet = 0
        movie_prompt = 0
        fake_lamp1 = 0
        no_profile_context = 0
        debug_files = []
        for dirpath, _, filenames in os.walk(debug_root):
            for name in filenames:
                if name.endswith(".jsonl"):
                    debug_files.append(os.path.join(dirpath, name))
        if debug_files:
            _add(results, "PASS", f"debug prompt jsonl files present ({len(debug_files)})")
        else:
            _add(results, "FAIL", "no debug prompt jsonl files found")
        for path in debug_files:
            task = os.path.basename(os.path.dirname(path))
            for row in _read_jsonl(path):
                if row.get("gold_label_in_current_instruction") is True:
                    leak_count += 1
                prompt = str(row.get("prompt", "")).lower()
                if task == "LaMP-7" and "next tweet" in prompt:
                    next_tweet += 1
                if task == "LaMP-2" and ("which tag does this movie" in prompt or "movie description" in prompt):
                    movie_prompt += 1
                if task == "LaMP-1" and ("user selected citation:" in prompt or "user selected reference:" in prompt or "historical citation label:" in prompt):
                    fake_lamp1 += 1
                if row.get("prompt_method") == "no_profile" and ("### user history" in prompt or "### user profile" in prompt or "user history:" in prompt or "user profile:" in prompt):
                    no_profile_context += 1
        if leak_count:
            _add(results, "FAIL", f"gold_label_in_current_instruction true in {leak_count} debug rows")
        else:
            _add(results, "PASS", "gold_label_in_current_instruction is false in debug prompts")
        if no_profile_context:
            _add(results, "FAIL", f"no_profile debug prompts contain user history/profile context in {no_profile_context} rows")
        else:
            _add(results, "PASS", "no_profile debug prompts do not inject user history or profile")
        if next_tweet:
            _add(results, "FAIL", "LaMP-7 debug prompts contain next-tweet wording")
        else:
            _add(results, "PASS", "LaMP-7 debug prompts use paraphrasing, not next-tweet wording")
        if movie_prompt:
            _add(results, "FAIL", "LaMP-2 debug prompts contain movie-tag wording")
        else:
            _add(results, "PASS", "LaMP-2 debug prompts avoid movie-tag wording")
        if fake_lamp1:
            _add(results, "FAIL", "LaMP-1 debug prompts contain fake citation decision history")
        else:
            _add(results, "PASS", "LaMP-1 debug prompts do not fake citation decision history")

    if any(level == "FAIL" for level, _ in results):
        return "FAIL", results
    if any(level == "WARN" for level, _ in results):
        return "WARN", results
    return "PASS", results


def check(root: str, audit_dir: str = DEFAULT_AUDIT_DIR) -> Tuple[str, List[Tuple[str, str]]]:
    results: List[Tuple[str, str]] = []
    lamp2_variant = _read_lamp2_variant(audit_dir)
    if not os.path.isdir(root):
        return "FAIL", [("FAIL", f"output_dir does not exist: {root}")]
    if os.path.exists(os.path.join(root, "proper_style_prompt_baseline_table.md")):
        return _check_fullkv_prompt_baseline(root, audit_dir, lamp2_variant)
    task_dirs = _task_dirs(root)
    if not task_dirs:
        return "FAIL", [("FAIL", "missing task directory such as LaMP-2")]

    for task_dir in task_dirs:
        task = os.path.basename(task_dir)
        metrics_path = os.path.join(task_dir, "metrics.csv")
        rows = _read_csv(metrics_path)
        if not rows:
            _add(results, "FAIL", f"{task}: missing or empty metrics.csv")
            continue
        _add(results, "PASS", f"{task}: metrics.csv present")

        fields = set(rows[0].keys())
        required_metric_fields = {"compression_status", "compression_triggered", "avg_compression_ratio", "avg_retention_drop_tokens", "instruction_tail_check_pass_rate", "query_tail_check_pass_rate"}
        missing_fields = required_metric_fields - fields
        if missing_fields:
            _add(results, "FAIL", f"{task}: metrics missing fields {sorted(missing_fields)}")
        else:
            _add(results, "PASS", f"{task}: metrics contain compression/debug summary fields")

        if task == "LaMP-1":
            if all(r.get("main_metric") == "accuracy" for r in rows) and "macro_f1" in fields:
                _add(results, "PASS", "LaMP-1 metric mapping uses accuracy/macro_f1")
            else:
                _add(results, "FAIL", "LaMP-1 metric mapping must use accuracy/macro_f1 with main_metric=accuracy")
        if task == "LaMP-3":
            if all(r.get("main_metric") == "mae" for r in rows) and all(r.get("metric_direction") == "lower_is_better" for r in rows):
                _add(results, "PASS", "LaMP-3 main metric is mae with lower_is_better direction")
            else:
                _add(results, "FAIL", "LaMP-3 main_metric must be mae and metric_direction must be lower_is_better")
            no_full = next((r for r in rows if r.get("prompt_method") == "no_profile" and r.get("kv_method") == "full_kv"), None)
            if no_full is not None:
                base = _as_float(no_full.get("main_score"))
                bad_gain = []
                bad_drop = []
                full_by_prompt = {r.get("prompt_method"): _as_float(r.get("main_score")) for r in rows if r.get("kv_method") == "full_kv"}
                for r in rows:
                    score = _as_float(r.get("main_score"))
                    gain = _as_float(r.get("personalization_gain"))
                    if base is not None and score is not None and gain is not None and abs(gain - (base - score)) > 1e-3:
                        bad_gain.append(r.get("prompt_method"))
                    if r.get("kv_method") != "full_kv":
                        ref = full_by_prompt.get(r.get("prompt_method"))
                        drop = _as_float(r.get("compression_drop"))
                        if ref is not None and score is not None and drop is not None and abs(drop - (score - ref)) > 1e-3:
                            bad_drop.append(f"{r.get('prompt_method')}__{r.get('kv_method')}")
                if bad_gain:
                    _add(results, "FAIL", f"LaMP-3 personalization_gain is not lower-is-better for {bad_gain[:5]}")
                else:
                    _add(results, "PASS", "LaMP-3 personalization_gain follows lower-is-better direction")
                if bad_drop:
                    _add(results, "FAIL", f"LaMP-3 compression_drop is not lower-is-better for {bad_drop[:5]}")
                else:
                    _add(results, "PASS", "LaMP-3 compression_drop follows lower-is-better direction")

        prompt_methods = {r.get("prompt_method", "") for r in rows}
        kv_methods = {r.get("kv_method") for r in rows}
        missing_kv = REQUIRED_KV - kv_methods
        if missing_kv:
            _add(results, "FAIL", f"{task}: missing KV methods {sorted(missing_kv)}")
        else:
            _add(results, "PASS", f"{task}: all required KV methods present")

        debug_dir = os.path.join(task_dir, "debug_prompts")
        icl = _read_jsonl(os.path.join(debug_dir, "icl_examples.jsonl"))
        if any(p.startswith("icl_") for p in prompt_methods):
            if not icl:
                _add(results, "FAIL", f"{task}: missing ICL debug prompts")
            else:
                ok, msg = _ids_subset(icl, "selected_history_ids")
                _add(results, "PASS" if ok else "FAIL", f"ICL: {msg}")
                ok, msg = _no_gold_marker(icl)
                _add(results, "PASS" if ok else "FAIL", f"ICL: {msg}")
                if all("selected_history_ids" in r and "requested_k" in r and "actual_selected_k" in r for r in icl[:10]):
                    _add(results, "PASS", "ICL records selected history ids and requested/actual k")
                else:
                    _add(results, "FAIL", "ICL debug rows missing selected ids or requested/actual k")
                random_rows = [r for r in icl if str(r.get("prompt_method", "")).startswith("icl_random")]
                if random_rows:
                    if all(r.get("seed") is not None and r.get("icl_strategy") == "random" for r in random_rows[:20]):
                        _add(results, "PASS", "ICL random records seed and random strategy for reproducibility")
                    else:
                        _add(results, "FAIL", "ICL random does not record seed/random strategy")

        rag = _read_jsonl(os.path.join(debug_dir, "rag_examples.jsonl"))
        if any(p == "rag" or p.startswith("rag_k") for p in prompt_methods):
            if not rag:
                _add(results, "FAIL", f"{task}: missing RAG debug prompts")
            else:
                ok, msg = _ids_subset(rag, "retrieved_history_ids")
                _add(results, "PASS" if ok else "FAIL", f"RAG retrieves only from current user history: {msg}")
                ok, msg = _no_gold_marker(rag)
                _add(results, "PASS" if ok else "FAIL", f"RAG: {msg}")
                if all("retrieval_scores" in r and "requested_k" in r and "actual_selected_k" in r for r in rag[:10]):
                    _add(results, "PASS", "RAG records retrieval scores and requested/actual k")
                else:
                    _add(results, "FAIL", "RAG debug rows missing retrieval scores or requested/actual k")

        pag = _read_jsonl(os.path.join(debug_dir, "pag_examples.jsonl"))
        if any(p.startswith("pag") for p in prompt_methods):
            if not pag:
                _add(results, "FAIL", f"{task}: missing PAG debug prompts")
            else:
                ok, msg = _ids_subset(pag, "selected_history_ids")
                _add(results, "PASS" if ok else "FAIL", f"PAG: {msg}")
                ok, msg = _no_gold_marker(pag)
                _add(results, "PASS" if ok else "FAIL", f"PAG: {msg}")
                if all("### User Instruction" in str(r.get("prompt", "")) for r in pag[:10]):
                    _add(results, "PASS", "PAG/PAG_RAG prompts contain explicit User Instruction section")
                else:
                    _add(results, "FAIL", "PAG/PAG_RAG prompt missing User Instruction section")
                if any(r.get("history_source") == "pag_rag" for r in pag) or not any(p.startswith("pag_rag") for p in prompt_methods):
                    _add(results, "PASS", "PAG_RAG is distinguished from PAG")
                else:
                    _add(results, "FAIL", "PAG_RAG rows are not distinguished from PAG")

        prompt_debug_rows = _prompt_debug_rows(debug_dir)
        if prompt_debug_rows:
            prompts = [str(r.get("prompt", "")) for r in prompt_debug_rows[:100]]
            lows = [p.lower() for p in prompts]
            if task == "LaMP-1":
                if all("citation-identification" in p and "answer with only" in p for p in lows):
                    _add(results, "PASS", "LaMP-1 prompts use citation identification template, not fallback")
                else:
                    _add(results, "FAIL", "LaMP-1 prompts still look like fallback or non-citation templates")
            if task == "LaMP-7":
                if any("next tweet" in p or "write the next tweet" in p for p in lows):
                    _add(results, "FAIL", "LaMP-7 uses next-tweet generation wording")
                elif all("rewrite the following tweet" in p and "original tweet" in p and "rewritten tweet" in p for p in lows):
                    _add(results, "PASS", "LaMP-7 uses tweet paraphrasing prompt")
                else:
                    _add(results, "FAIL", "LaMP-7 prompt does not clearly use paraphrasing wording")
            if task == "LaMP-2" and lamp2_variant == "article_or_news_category":
                if any("which tag does this movie" in p or "movie description" in p for p in lows):
                    _add(results, "FAIL", "LaMP-2 local article/category task uses movie-tag prompt")
                elif all("category" in p and "article" in p for p in lows):
                    _add(results, "PASS", "LaMP-2 uses local article/news category prompt")
                else:
                    _add(results, "FAIL", "LaMP-2 prompt does not clearly use local article/news category label space")

        debug_kv = _debug_kv_rows(root, task_dir)
        if not debug_kv:
            _add(results, "FAIL", f"{task}: missing debug_kv_retention.jsonl")
        else:
            _add(results, "PASS", f"{task}: debug_kv_retention.jsonl present")
            bad_tail = [r for r in debug_kv if r.get("contains_user_instruction") is not True or r.get("user_instruction_at_tail") is not True]
            if bad_tail:
                _add(results, "FAIL", f"User Instruction is not placed at prompt tail for {len(bad_tail)} debug rows")
            else:
                _add(results, "PASS", "User Instruction is placed at prompt tail")
            bad_query = [r for r in debug_kv if r.get("contains_current_query") is not True]
            if bad_query:
                _add(results, "FAIL", f"current query missing from prompt tail for {len(bad_query)} debug rows")
            else:
                _add(results, "PASS", "current query appears in prompt tail")
            bad_retention = [r for r in debug_kv if r.get("kv_method") in COMPRESSED_KV and r.get("compression_ratio", 1.0) < 1.0 and r.get("retains_prompt_tail") is not True]
            if bad_retention:
                _add(results, "FAIL", f"compressed KV lost prompt tail for {len(bad_retention)} debug rows")
            else:
                _add(results, "PASS", "compressed KV retains prompt tail according to retained indices")

        for row in rows:
            kv = row.get("kv_method")
            prompt = row.get("prompt_method")
            status = row.get("compression_status", "")
            if kv == "full_kv":
                if status == "FULL_KV_REFERENCE":
                    continue
                _add(results, "FAIL", f"{prompt}__{kv}: full_kv compression_status should be FULL_KV_REFERENCE")
            elif status == "COMPRESSED":
                continue
            elif status == "NO_COMPRESSION_TRIGGERED_SHORT_PROMPT" and str(prompt).startswith("no_profile"):
                _add(results, "WARN", f"{prompt}__{kv}: no_profile did not trigger compression because prompt length < kv_budget")
            elif status == "PARTIAL_COMPRESSION":
                _add(results, "WARN", f"{prompt}__{kv}: only partial samples triggered compression")
            elif status == "NO_COMPRESSION_TRIGGERED":
                _add(results, "FAIL", f"{prompt}__{kv}: compressed KV method did not trigger compression")
            elif status == "DEBUG_REQUIRED":
                _add(results, "FAIL", f"{prompt}__{kv}: DEBUG_REQUIRED in compression_status")
            else:
                _add(results, "FAIL", f"{prompt}__{kv}: unknown or empty compression_status={status!r}")

        h2o_rows = [r for r in rows if r.get("kv_method") == "h2o_shared"]
        if h2o_rows:
            if all("correctness-oriented" in str(r.get("kv_memory_note", "")) and "memory-saving" not in str(r.get("kv_memory_note", "")).lower() for r in h2o_rows):
                _add(results, "PASS", "h2o_shared is marked as correctness-oriented, not memory-saving")
            else:
                _add(results, "FAIL", "h2o_shared memory note is missing or mischaracterized")

        profile_path = os.path.join(root, "profiles", task, "user_profiles.jsonl")
        profile_check_path = os.path.join(root, "profile_cache_check.json")
        if any(p.startswith("pag") for p in prompt_methods):
            profiles = _read_jsonl(profile_path)
            if profiles:
                _add(results, "PASS", f"{task}: PAG profile cache exists and is non-empty")
                profile_texts = [str(r.get("profile", "")).strip() for r in profiles]
                dup_ratio = max(Counter(profile_texts).values()) / max(1, len(profile_texts))
                if dup_ratio >= 0.8 and len(profile_texts) > 1:
                    _add(results, "WARN", f"profile duplicate ratio is high ({dup_ratio:.3f}); inspect for constant-profile degeneration")
                else:
                    _add(results, "PASS", "profile cache is not obviously a constant profile")
            else:
                _add(results, "FAIL", f"{task}: PAG profile cache missing or empty")
            if os.path.exists(profile_check_path):
                obj = _read_json(profile_check_path)
                if obj.get("all_required_fields_present") and obj.get("profile_prompt_task_specific"):
                    _add(results, "PASS", "profile_cache_check.json validates required fields and task-specific prompts")
                else:
                    _add(results, "FAIL", "profile_cache_check.json reports missing fields or non-task-specific prompts")
                for warning in obj.get("warnings", []):
                    _add(results, "WARN", f"profile cache warning: {warning}")
            else:
                _add(results, "FAIL", "missing profile_cache_check.json")

        counts = _status_counts(rows)
        _add(results, "PASS", f"{task}: compression_status counts {dict(counts)}")

    if any(level == "FAIL" for level, _ in results):
        return "FAIL", results
    if any(level == "WARN" for level, _ in results):
        return "WARN", results
    return "PASS", results


def _suggested_fix(message: str) -> str:
    low = message.lower()
    if "full_kv" in low or "compressed kv" in low or "window_kv" in low:
        return "Ensure the main config contains only kv_methods: [full_kv] and rerun the affected task/method."
    if "pag_rag" in low:
        return "Remove pag_rag from prompt_methods for the PROPER-style main table."
    if "lamp-1" in low and "citation" in low:
        return "Re-run the LaMP-1 history formatter safeguard and inspect LaMP-1 debug prompts."
    if "lamp-2" in low or "movie" in low:
        return "Keep LaMP-2 on the local article/news category template and local label space."
    if "lamp-3" in low or "gain" in low or "mae" in low:
        return "Check LaMP-3 metric mapping: main_metric=mae, metric_direction=lower_is_better, gain=no_profile_mae-current_mae."
    if "debug" in low:
        return "Regenerate debug prompts for the affected task/method and inspect prompt construction."
    if "manifest" in low:
        return "Regenerate run_manifest.json after all task/method outputs are written."
    if "profile" in low:
        return "Regenerate or inspect PAG profile cache and profile_cache_check.json."
    return "Inspect the failed artifact, fix the corresponding config/template/output path, and rerun only the affected task/method."


def _write_reports(output_dir: str, status: str, results: List[Tuple[str, str]], json_output: str | None, md_output: str | None, update_manifest: bool = False) -> None:
    failed = [message for level, message in results if level == "FAIL"]
    warnings = [message for level, message in results if level == "WARN"]
    suggestions = []
    for message in failed:
        fix = _suggested_fix(message)
        if fix not in suggestions:
            suggestions.append(fix)
    report = {
        "status": status,
        "output_dir": output_dir,
        "failed_items": failed,
        "warnings": warnings,
        "suggested_fix": suggestions,
        "checks": [{"status": level, "message": message} for level, message in results],
    }
    if json_output:
        os.makedirs(os.path.dirname(os.path.abspath(json_output)), exist_ok=True)
        with open(json_output, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
    if md_output:
        os.makedirs(os.path.dirname(os.path.abspath(md_output)), exist_ok=True)
        lines = ["# Reproducibility Check", "", f"status: {status}", ""]
        if failed:
            lines.extend(["## Failed Items", ""])
            lines.extend(f"- {x}" for x in failed)
            lines.append("")
        if warnings:
            lines.extend(["## Warnings", ""])
            lines.extend(f"- {x}" for x in warnings)
            lines.append("")
        if suggestions:
            lines.extend(["## Suggested Fix", ""])
            lines.extend(f"- {x}" for x in suggestions)
            lines.append("")
        lines.extend(["## Checks", ""])
        lines.extend(f"- [{level}] {message}" for level, message in results)
        with open(md_output, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    if update_manifest:
        manifest_path = os.path.join(output_dir, "run_manifest.json")
        if os.path.exists(manifest_path):
            try:
                manifest = _read_json(manifest_path)
                manifest["reproducibility_check_status"] = status
                if json_output:
                    manifest["check_report_path"] = json_output
                if md_output:
                    manifest["check_report_md_path"] = md_output
                with open(manifest_path, "w", encoding="utf-8") as f:
                    json.dump(manifest, f, ensure_ascii=False, indent=2)
            except Exception:
                pass


def main():
    ap = argparse.ArgumentParser(description="Check prompt KV reproducibility artifacts.")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--audit_dir", default=DEFAULT_AUDIT_DIR)
    ap.add_argument("--json_output", default=None)
    ap.add_argument("--md_output", default=None)
    ap.add_argument("--update_manifest", action="store_true")
    args = ap.parse_args()
    status, results = check(args.output_dir, audit_dir=args.audit_dir)
    _write_reports(args.output_dir, status, results, args.json_output, args.md_output, args.update_manifest)
    print(status)
    for level, message in results:
        print(f"[{level}] {message}")
    if status == "FAIL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Validate artifacts and invariants for the frozen-v2 KV robustness pilot."""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from typing import Dict, List, Optional

from src.utils.io import read_json, read_jsonl, read_yaml, write_json


REQUIRED_TASKS = ["LaMP-1", "LaMP-2", "LaMP-3", "LaMP-4", "LaMP-5", "LaMP-7"]
REQUIRED_METHODS = ["no_profile", "icl_recent", "rag", "majority_profile_pag", "proper_style_pag"]
REQUIRED_POLICIES = ["full_kv", "streamingllm_approx", "h2o_shared"]


def parse_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n", "", "nan", "none", "null"}:
        return False
    raise ValueError(f"Cannot parse bool: {value!r}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Check KV robustness pilot v2 artifacts.")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--no-write", action="store_true", help="Evaluate without modifying the output directory.")
    return parser.parse_args(argv)


def _read_csv(path: str) -> List[dict]:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _as_float(value) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _sample_key(sample_id, user_id) -> str:
    return json.dumps([str(sample_id or ""), str(user_id or "")], ensure_ascii=True, separators=(",", ":"))


def _add(checks: List[dict], name: str, ok: bool, note: str = "") -> None:
    checks.append({"name": name, "status": "PASS" if ok else "FAIL", "note": note})


def _artifact_exists(paths: dict) -> List[str]:
    required = ("predictions", "generation_stats", "kv_stats", "debug_prompts", "metrics")
    return [name for name in required if not paths.get(name) or not os.path.exists(paths[name])]


def _expected_sample_keys(sample_manifest: dict) -> List[str]:
    return [str(row.get("sample_key", "")) for row in sample_manifest.get("samples", [])]


def _reference_rows(path: str) -> List[dict]:
    return read_jsonl(path) if path and os.path.exists(path) else []


def _check_prompt_semantics(checks: List[dict], task: str, method: str, rows: List[dict]) -> None:
    if not rows:
        _add(checks, f"{task}/{method}: debug prompts present", False, "empty debug prompt file")
        return
    _add(checks, f"{task}/{method}: debug prompts present", True, str(len(rows)))
    _add(
        checks,
        f"{task}/{method}: frozen debug prompt match",
        all(parse_bool(row.get("reference_prompt_match")) for row in rows),
        str(sum(parse_bool(row.get("reference_prompt_match")) for row in rows)),
    )
    _add(
        checks,
        f"{task}/{method}: no gold leakage",
        all(not row.get("gold_label_in_current_instruction") for row in rows),
    )
    if method == "no_profile":
        _add(
            checks,
            f"{task}/no_profile: no history or profile injection",
            all(not row.get("contains_user_profile") and not row.get("contains_user_history") for row in rows),
        )
    if method == "rag":
        _add(
            checks,
            f"{task}/rag: no generated profile",
            all(not row.get("contains_user_profile") and not str(row.get("profile", "")).strip() for row in rows),
        )
    if method == "majority_profile_pag":
        _add(
            checks,
            f"{task}/majority_profile_pag: retained weak profile-prior behavior",
            all(str(row.get("history_source", "")).startswith("pag_") for row in rows),
        )
    if method == "proper_style_pag":
        _add(
            checks,
            f"{task}/proper_style_pag: rich profile plus top-1 retrieval",
            all(
                (row.get("actual_selected_k") or 0) <= 1
                and row.get("history_source") == "proper_style_pag_top1_bm25"
                and not row.get("uses_all_or_truncated_history")
                for row in rows
            ),
        )
    if task == "LaMP-1":
        _add(
            checks,
            "LaMP-1: no fake historical citation decision",
            all(not row.get("fake_lamp1_citation_decision") for row in rows),
        )
    if task == "LaMP-2":
        prompts = [str(row.get("prompt", "")).lower() for row in rows]
        _add(
            checks,
            "LaMP-2: local article/news classification prompt",
            all(not row.get("lamp2_movie_prompt") and "which tag does this movie" not in prompt for row, prompt in zip(rows, prompts)),
        )
    if task == "LaMP-7":
        prompts = [str(row.get("prompt", "")).lower() for row in rows]
        _add(
            checks,
            "LaMP-7: tweet paraphrasing, not next-tweet generation",
            all(not row.get("lamp7_next_tweet") and "next tweet" not in prompt and "rewrite" in prompt for row, prompt in zip(rows, prompts)),
        )


def _check_profile_reuse(checks: List[dict], manifest: dict, selected_tasks: List[str]) -> None:
    profile = manifest.get("profile_cache_reuse") or {}
    for task in selected_tasks:
        majority = (profile.get(task) or {}).get("majority_profile_pag", {})
        proper = (profile.get(task) or {}).get("proper_style_pag", {})
        _add(
            checks,
            f"{task}: profile cache reuse is read-only",
            bool(majority.get("cache_reused_read_only"))
            and bool(proper.get("cache_reused_read_only"))
            and not majority.get("profile_generation_called")
            and not proper.get("profile_generation_called"),
        )
        _add(
            checks,
            f"{task}: proper_style profile is richer than majority profile",
            _as_float(proper.get("avg_profile_tokens")) is not None
            and _as_float(majority.get("avg_profile_tokens")) is not None
            and float(proper["avg_profile_tokens"]) > max(float(majority["avg_profile_tokens"]) * 1.5, float(majority["avg_profile_tokens"]) + 8),
            f"proper={proper.get('avg_profile_tokens')} majority={majority.get('avg_profile_tokens')}",
        )


def _check_scores_and_drops(checks: List[dict], rows: List[dict], tolerance: float, selected_tasks: List[str]) -> None:
    by_key = {(row.get("task"), row.get("prompt_method"), row.get("kv_policy")): row for row in rows}
    for task in selected_tasks:
        for method in REQUIRED_METHODS:
            full = by_key.get((task, method, "full_kv"))
            _add(checks, f"{task}/{method}: full_kv row present", full is not None)
            if full is None:
                continue
            score = _as_float(full.get("main_score"))
            reference = _as_float(full.get("full_kv_reference_score"))
            delta = _as_float(full.get("full_kv_reproduction_delta"))
            aligned = score is not None and reference is not None and abs(score - reference) <= tolerance
            _add(
                checks,
                f"{task}/{method}: full_kv reproduces frozen reference",
                aligned and full.get("full_kv_alignment_status") == "PASS",
                f"pilot={score} reference={reference} delta={delta} tolerance={tolerance}",
            )
            for policy in ("streamingllm_approx", "h2o_shared"):
                row = by_key.get((task, method, policy))
                _add(checks, f"{task}/{method}/{policy}: metric row present", row is not None)
                if row is None:
                    continue
                compressed = _as_float(row.get("main_score"))
                anchor = _as_float(row.get("full_kv_reference_score"))
                drop = _as_float(row.get("compression_drop"))
                expected = None
                if compressed is not None and anchor is not None:
                    expected = compressed - anchor if row.get("metric_direction") == "lower_is_better" else anchor - compressed
                valid_drop = expected is not None and drop is not None and abs(drop - expected) <= 1e-4
                _add(
                    checks,
                    f"{task}/{method}/{policy}: compression_drop direction",
                    valid_drop,
                    f"drop={drop} expected={expected}",
                )
                relative = _as_float(row.get("relative_drop"))
                if anchor == 0:
                    relative_valid = row.get("relative_drop") in (None, "")
                else:
                    relative_valid = drop is not None and relative is not None and abs(relative - (drop / abs(anchor))) <= 1e-5
                _add(
                    checks,
                    f"{task}/{method}/{policy}: relative_drop direction",
                    relative_valid,
                )
                manual_expected = drop is not None and drop < 0
                _add(
                    checks,
                    f"{task}/{method}/{policy}: negative drop marked for manual inspection",
                    parse_bool(row.get("needs_manual_inspection")) == manual_expected,
                )
        if task == "LaMP-3":
            task_rows = [row for row in rows if row.get("task") == task]
            _add(
                checks,
                "LaMP-3: MAE lower-is-better",
                all(row.get("main_metric") == "mae" and row.get("metric_direction") == "lower_is_better" for row in task_rows),
            )


def evaluate(output_dir: str) -> dict:
    root = os.path.abspath(output_dir)
    checks: List[dict] = []
    manifest_path = os.path.join(root, "run_manifest.json")
    if not os.path.exists(manifest_path):
        return {
            "status": "FAIL",
            "scope": "unknown",
            "checks": [{"name": "run_manifest_present", "status": "FAIL", "note": manifest_path}],
            "failed_items": [{"name": "run_manifest_present", "status": "FAIL", "note": manifest_path}],
            "suggested_fix": ["Run the pilot runner from a valid output directory."],
        }
    manifest = read_json(manifest_path)
    selected_tasks = [str(task) for task in manifest.get("selected_task_list") or []]
    scope = "full_matrix" if selected_tasks == REQUIRED_TASKS else "task_subset"
    _add(checks, "run_manifest_required_keys", all(key in manifest for key in (
        "reference_output_dir", "method_list", "kv_policy_list", "policy_configs", "sample_manifests",
        "profile_cache_reuse", "status_per_task_method_policy", "artifact_files", "table_paths",
    )))
    _add(checks, "selected_tasks_supported", bool(selected_tasks) and set(selected_tasks).issubset(set(REQUIRED_TASKS)), str(selected_tasks))
    _add(checks, "prompt_methods_match_frozen_v2", manifest.get("method_list") == REQUIRED_METHODS, str(manifest.get("method_list")))
    _add(checks, "kv_policies_match_pilot", manifest.get("kv_policy_list") == REQUIRED_POLICIES, str(manifest.get("kv_policy_list")))
    _add(checks, "window_kv_excluded", "window_kv" not in (manifest.get("kv_policy_list") or []) and not manifest.get("window_kv_included"))
    _add(checks, "no_strict_policy_reimplementation", manifest.get("strict_policy_reimplementation_attempted") is False)
    _add(checks, "profile_generation_not_called", manifest.get("profile_generation_called") is False)
    _add(checks, "frozen_reference_dir_exists", os.path.isdir(str(manifest.get("reference_output_dir", ""))))

    config_path = os.path.join(root, "config.yaml")
    cfg = read_yaml(config_path) if os.path.exists(config_path) else {}
    tolerance = float(cfg.get("full_kv_score_tolerance", 0.0001))
    preflight_path = os.path.join(root, "preflight_check.json")
    preflight = read_json(preflight_path) if os.path.exists(preflight_path) else {}
    _add(checks, "preflight_pass", preflight.get("status") == "PASS", str(preflight.get("status")))

    policy_configs = manifest.get("policy_configs") or {}
    required_policy_fields = {
        "full_kv": {"configured_kv_budget"},
        "streamingllm_approx": {"kv_budget", "sink_size", "effective_recent_size"},
        "h2o_shared": {"kv_budget", "heavy_ratio", "recent_ratio", "shared_keep_indices_across_layers"},
    }
    for policy, fields in required_policy_fields.items():
        params = policy_configs.get(policy) or {}
        _add(checks, f"{policy}: policy parameters recorded", fields.issubset(set(params)), str(sorted(set(fields) - set(params))))

    rows = _read_csv(os.path.join(root, "metrics.csv"))
    expected_combos = {(task, method, policy) for task in selected_tasks for method in REQUIRED_METHODS for policy in REQUIRED_POLICIES}
    observed_combos = {(row.get("task"), row.get("prompt_method"), row.get("kv_policy")) for row in rows}
    _add(checks, "complete_task_method_policy_matrix", observed_combos == expected_combos, f"observed={len(observed_combos)} expected={len(expected_combos)}")
    status_map = manifest.get("status_per_task_method_policy") or {}
    incomplete = []
    for task, method, policy in sorted(expected_combos):
        key = f"{task}__{method}__{policy}"
        if status_map.get(key) != "COMPLETED":
            incomplete.append(f"{key}:{status_map.get(key, 'MISSING')}")
    _add(checks, "no_task_method_policy_silently_skipped", not incomplete, ", ".join(incomplete[:5]))

    sample_manifests = manifest.get("sample_manifests") or {}
    prompt_hashes: Dict[tuple, Dict[str, List[str]]] = defaultdict(dict)
    debug_by_task_method: Dict[tuple, List[dict]] = defaultdict(list)
    for task in selected_tasks:
        path = sample_manifests.get(task, "")
        sample_manifest = read_json(path) if path and os.path.exists(path) else {}
        expected_keys = _expected_sample_keys(sample_manifest)
        _add(checks, f"{task}: sample manifest present", bool(sample_manifest), path)
        _add(checks, f"{task}: locked sample count", len(expected_keys) == int(cfg.get("max_samples", 500)), str(len(expected_keys)))
        _add(checks, f"{task}: locked sample ids unique", len(expected_keys) == len(set(expected_keys)), str(len(expected_keys)))
        reference_paths = sample_manifest.get("reference_prediction_paths") or {}
        for method in REQUIRED_METHODS:
            reference_rows = _reference_rows(reference_paths.get(method, ""))
            reference_keys = [_sample_key(row.get("sample_id", row.get("id", "")), row.get("user_id", "")) for row in reference_rows]
            _add(checks, f"{task}/{method}: sample manifest matches frozen reference", reference_keys == expected_keys, str(len(reference_keys)))
            for policy in REQUIRED_POLICIES:
                key = f"{task}__{method}__{policy}"
                paths = (manifest.get("artifact_files") or {}).get(key, {})
                missing = _artifact_exists(paths)
                _add(checks, f"{key}: required artifacts exist", not missing, ", ".join(missing))
                prediction_rows = read_jsonl(paths["predictions"]) if not missing else []
                stats_rows = read_jsonl(paths["generation_stats"]) if not missing else []
                kv_rows = read_jsonl(paths["kv_stats"]) if not missing else []
                debug_rows = read_jsonl(paths["debug_prompts"]) if not missing else []
                prediction_keys = [_sample_key(row.get("sample_id", row.get("id", "")), row.get("user_id", "")) for row in prediction_rows]
                stats_keys = [_sample_key(row.get("sample_id", row.get("id", "")), row.get("user_id", "")) for row in stats_rows]
                kv_keys = [_sample_key(row.get("sample_id", row.get("id", "")), row.get("user_id", "")) for row in kv_rows]
                _add(checks, f"{key}: prediction sample ids align", prediction_keys == expected_keys, str(len(prediction_keys)))
                _add(checks, f"{key}: generation stats sample ids align", stats_keys == expected_keys, str(len(stats_keys)))
                _add(checks, f"{key}: KV stats sample ids align", kv_keys == expected_keys, str(len(kv_keys)))
                _add(checks, f"{key}: KV policy recorded per sample", all(row.get("kv_policy") == policy for row in kv_rows), str(len(kv_rows)))
                prompt_hashes[(task, method)][policy] = [str(row.get("prompt_sha256", "")) for row in prediction_rows]
                debug_by_task_method[(task, method)].extend(debug_rows)
        for method in REQUIRED_METHODS:
            hash_sets = prompt_hashes[(task, method)]
            full_hashes = hash_sets.get("full_kv", [])
            _add(
                checks,
                f"{task}/{method}: identical prompt hashes across KV policies",
                bool(full_hashes) and all(hash_sets.get(policy, []) == full_hashes for policy in REQUIRED_POLICIES),
            )
            _check_prompt_semantics(checks, task, method, debug_by_task_method[(task, method)])

    _check_profile_reuse(checks, manifest, selected_tasks)
    _check_scores_and_drops(checks, rows, tolerance, selected_tasks)

    table_paths = manifest.get("table_paths") or {}
    expected_tables = {
        "kv_robustness_table_csv", "kv_robustness_table_md", "compression_drop_table_csv", "compression_drop_table_md",
        "method_robustness_summary_csv", "method_robustness_summary_md", "policy_summary_csv", "policy_summary_md",
    }
    _add(checks, "all_table_paths_recorded", expected_tables.issubset(set(table_paths)), str(sorted(expected_tables - set(table_paths))))
    _add(checks, "all_table_files_exist", all(os.path.exists(path) for path in table_paths.values()), "")
    policy_summary_path = table_paths.get("policy_summary_md", "")
    policy_text = open(policy_summary_path, "r", encoding="utf-8").read() if policy_summary_path and os.path.exists(policy_summary_path) else ""
    _add(
        checks,
        "streamingllm_approximation_disclosure_present",
        "pre-RoPE key cache" in policy_text and "rolling positional re-indexing" in policy_text,
    )
    _add(
        checks,
        "h2o_shared_approximation_disclosure_present",
        "H2O-style shared" in policy_text and "strict H2O" in policy_text,
    )

    failed = [check for check in checks if check["status"] == "FAIL"]
    status = "FAIL" if failed else "PASS"
    if status == "PASS" and scope != "full_matrix":
        status = "PARTIAL"
    suggested_fix = []
    if failed:
        suggested_fix = [
            "Inspect the first failed task/method/policy artifact and its failure.json, if present.",
            "Do not interpret compressed-policy drops until every full_kv rerun matches the frozen v2 reference.",
            "Resume only failed task-method-policy combinations with RESUME=1 after a minimal fix.",
        ]
    return {
        "status": status,
        "scope": scope,
        "checks": checks,
        "failed_items": failed,
        "suggested_fix": suggested_fix,
    }


def write_report(output_dir: str, report: dict) -> None:
    root = os.path.abspath(output_dir)
    write_json(os.path.join(root, "kv_reproducibility_check.json"), report)
    lines = [
        "# KV Robustness Pilot v2 Reproducibility Check",
        "",
        f"status: {report.get('status')}",
        f"scope: {report.get('scope')}",
        "",
    ]
    if report.get("failed_items"):
        lines.extend(["## Failed Items", ""])
        lines.extend(f"- {item['name']}: {item.get('note', '')}" for item in report["failed_items"])
        lines.append("")
    if report.get("suggested_fix"):
        lines.extend(["## Suggested Fix", ""])
        lines.extend(f"- {item}" for item in report["suggested_fix"])
        lines.append("")
    lines.extend(["## Checks", ""])
    lines.extend(f"- [{item['status']}] {item['name']} {item.get('note', '')}" for item in report.get("checks", []))
    with open(os.path.join(root, "kv_reproducibility_check.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main(argv=None):
    args = parse_args(argv)
    report = evaluate(args.output_dir)
    if not args.no_write:
        write_report(args.output_dir, report)
    print(json.dumps({"status": report.get("status"), "output_dir": os.path.abspath(args.output_dir)}, ensure_ascii=False))
    if report.get("status") == "FAIL":
        raise SystemExit("KV robustness pilot check failed")


if __name__ == "__main__":
    main()

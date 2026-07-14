"""Run local LaMP data audit.

This script is intended to be launched by scripts/submit_lamp_data_audit.sh.
"""
from __future__ import annotations

import argparse
import os
from typing import List

from src.data_audit.audit_report import render_schema_markdown, render_summary
from src.data_audit.label_space_audit import audit_metric_mapping, detect_lamp2_variant
from src.data_audit.lamp_schema_audit import audit_task_schema
from src.data_audit.prompt_template_audit import audit_prompt_templates
from src.utils.io import ensure_dir, read_yaml, timestamp_id, write_json, write_jsonl


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Audit local LaMP schemas and prompt/metric alignment.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--run_id", default=None)
    return ap.parse_args(argv)


def _resolve_data_root(cfg: dict) -> str:
    if cfg.get("data_root"):
        return str(cfg["data_root"])
    candidates = [
        "configs/prompt_kv/sanity_prompt_kv.yaml",
        "configs/lamp_kv_baselines.yaml",
        "configs/exp_first_round.yaml",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                obj = read_yaml(path)
            except Exception:
                continue
            for key in ("data_root", "data_dir", "input_path"):
                val = obj.get(key)
                if val and os.path.isdir(str(val)):
                    return str(val)
            data = obj.get("data", {}) if isinstance(obj.get("data"), dict) else {}
            for key in ("data_root", "data_dir", "input_path"):
                val = data.get(key)
                if val and os.path.isdir(str(val)):
                    return str(val)
    return os.environ.get("DATA_ROOT", "data")


def main(argv=None):
    args = parse_args(argv)
    cfg = read_yaml(args.config)
    run_id = args.run_id or os.environ.get("RUN_ID") or timestamp_id()
    data_root = _resolve_data_root(cfg)
    tasks: List[str] = list(cfg.get("tasks") or ["LaMP-1", "LaMP-2", "LaMP-3", "LaMP-4", "LaMP-5", "LaMP-7"])
    split = cfg.get("split", "dev")
    split_type = cfg.get("split_type", "user")
    output_root = cfg.get("output_root", "outputs/data_audit")
    run_name = cfg.get("run_name", "lamp_schema_audit")
    out_dir = ensure_dir(os.path.join(output_root, f"{run_name}_{run_id}"))
    examples_dir = ensure_dir(os.path.join(out_dir, "sample_examples"))

    print(f"project_root={os.getcwd()}")
    print(f"data_path={data_root}")
    print(f"tasks={tasks}")
    print(f"split={split}")
    print(f"split_type={split_type}")
    print(f"max_audit_samples={cfg.get('max_samples_per_task', 100)}")
    print(f"output_dir={out_dir}")
    print(f"run_id={run_id}")

    task_cfg = dict(cfg)
    task_cfg["data_root"] = data_root
    task_audits = []
    failures = []
    for task in tasks:
        try:
            audit = audit_task_schema(task, task_cfg)
            task_audits.append(audit)
            if cfg.get("save_examples", True):
                write_jsonl(os.path.join(examples_dir, f"{audit['task']}_examples.jsonl"), audit.get("examples", []))
            print(f"audited {audit['task']} samples={audit['basic_metadata']['num_samples_checked']}")
        except Exception as exc:
            failures.append({"task": task, "error": f"{type(exc).__name__}: {exc}"})
            print(f"audit_failed {task}: {type(exc).__name__}: {exc}")

    lamp2_audit = None
    for audit in task_audits:
        if audit.get("task") == "LaMP-2":
            lamp2_audit = detect_lamp2_variant(audit)
            break
    if lamp2_audit is None:
        lamp2_audit = {"task": "LaMP-2", "lamp2_variant_detection": {"detected_variant": "not_checked", "evidence": ["LaMP-2 was not audited"]}}

    prompt_rows = audit_prompt_templates(task_audits, lamp2_audit) if cfg.get("check_prompt_templates", True) else []
    metric_rows = audit_metric_mapping(task_audits) if cfg.get("check_metric_mapping", True) else []

    run_info = {
        "run_id": run_id,
        "config_path": args.config,
        "data_root": data_root,
        "tasks": tasks,
        "split": split,
        "split_type": split_type,
        "output_dir": out_dir,
        "failures": failures,
    }
    write_json(os.path.join(out_dir, "lamp_schema_audit.json"), {"run": run_info, "tasks": task_audits})
    write_json(os.path.join(out_dir, "lamp2_variant_audit.json"), lamp2_audit)
    write_json(os.path.join(out_dir, "prompt_template_alignment.json"), prompt_rows)
    write_json(os.path.join(out_dir, "metric_mapping_audit.json"), metric_rows)
    with open(os.path.join(out_dir, "lamp_schema_audit.md"), "w", encoding="utf-8") as f:
        f.write(render_schema_markdown(task_audits, lamp2_audit, prompt_rows, metric_rows))
    with open(os.path.join(out_dir, "summary_for_proper_reproduction.md"), "w", encoding="utf-8") as f:
        f.write(render_summary(task_audits, lamp2_audit, prompt_rows, metric_rows))
    write_json(os.path.join(out_dir, "run_status.json"), {**run_info, "num_tasks_audited": len(task_audits)})
    print(f"data_audit_output={out_dir}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

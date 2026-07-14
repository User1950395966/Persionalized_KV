"""Markdown report rendering for local LaMP data audits."""
from __future__ import annotations

from typing import List


def _join(vals):
    if isinstance(vals, list):
        return ", ".join(map(str, vals))
    return str(vals)


def _label_summary(audit: dict) -> str:
    out = audit.get("output_schema", {})
    if out.get("is_rating_like"):
        return "ratings " + _join(sorted(out.get("rating_value_distribution", {}).keys()))
    if out.get("is_generation_like"):
        st = out.get("target_text_length_stats", {})
        return f"free-form target, avg chars {st.get('avg_chars')}"
    labels = out.get("label_examples", [])
    return f"{out.get('num_unique_labels_checked')} labels: " + _join(labels[:6])


def render_schema_markdown(task_audits: List[dict], lamp2_variant: dict, prompt_rows: List[dict], metric_rows: List[dict]) -> str:
    prompt_by_task = {r["task"]: r for r in prompt_rows}
    metric_by_task = {r["task"]: r for r in metric_rows}
    lines = [
        "# Local LaMP Data Audit",
        "",
        "## Overview",
        "| Task | Detected Type | Input Schema | Output Schema | History Schema | Label Space / Target Type | Recommended Metric | Prompt Template Status |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for audit in task_audits:
        task = audit["task"]
        inp = audit.get("input_schema", {})
        out = audit.get("output_schema", {})
        hist = audit.get("history_schema", {})
        det = audit.get("task_type_detection", {})
        metrics = metric_by_task.get(task, {}).get("recommended_metrics", [])
        prompt = prompt_by_task.get(task, {})
        lines.append(
            f"| {task} | {det.get('detected_task_type')} | {inp.get('primary_input_field')} ({_join(inp.get('input_fields_detected', []))}) | "
            f"{out.get('primary_output_field')} | {hist.get('history_field_detected')} fields={_join(hist.get('history_item_fields_detected', [])[:5])} | "
            f"{_label_summary(audit)} | {_join(metrics)} | {prompt.get('status')} |"
        )
    l2 = lamp2_variant.get("lamp2_variant_detection", {}) if lamp2_variant else {}
    lines.extend([
        "",
        "## LaMP-2 Variant Detection",
        f"- Detected local variant: {l2.get('detected_variant')}",
        f"- Matches PROPER LaMP-2M movie-tagging: {l2.get('matches_movie_tagging')}",
        f"- Matches article/news category: {l2.get('matches_article_category')}",
        f"- Movie tag label overlap: {l2.get('movie_tag_label_overlap')}",
        "- Evidence: " + _join(l2.get("evidence", [])),
        "- Recommended naming in our experiments: use the local task name and variant, e.g. `LaMP-2_local_article_category` when detected as article/news category.",
        "- Note: PROPER table uses LaMP-2M movie-tagging variant. If local LaMP-2 differs, do not directly compare absolute scores against PROPER LaMP-2M.",
        "",
        "## Task Examples",
    ])
    for audit in task_audits:
        lines.append(f"### {audit['task']}")
        for ex in audit.get("examples", [])[:3]:
            lines.append(f"- id={ex.get('id')} input={ex.get('raw_input')} target={ex.get('raw_output')} history0={ex.get('raw_profile_first_item')}")
        lines.append("")
    lines.extend([
        "## Prompt Template Alignment",
        "| Task | Current Template | Matches Local Schema | Required Fix |",
        "|---|---|---|---|",
    ])
    for row in prompt_rows:
        lines.append(f"| {row['task']} | {row.get('current_prompt_template_name')} | {row.get('template_matches_local_schema')} | {row.get('required_fix') or 'None'} |")
    lines.extend([
        "",
        "## Metric Mapping",
        "| Task | Detected Type | Current Metrics | Recommended Metrics | Status |",
        "|---|---|---|---|---|",
    ])
    for row in metric_rows:
        lines.append(f"| {row['task']} | {row.get('detected_task_type')} | {_join(row.get('current_metrics', []))}; main={row.get('current_main_metric')} | {_join(row.get('recommended_metrics', []))} | {row.get('status')} |")
    lines.extend([
        "",
        "## Recommendation for PROPER-style Prompt Baseline Reproduction",
        "Next stage should run: LaMP-1/2/3/4/5/7 x no_profile/ICL/RAG/PAG x full_kv after resolving prompt and metric warnings.",
        "Use local task names and schemas. Do not force LaMP-2M movie-tag prompt unless local data confirms movie-tag variant.",
    ])
    return "\n".join(lines) + "\n"


def render_summary(task_audits: List[dict], lamp2_variant: dict, prompt_rows: List[dict], metric_rows: List[dict]) -> str:
    l2 = lamp2_variant.get("lamp2_variant_detection", {}) if lamp2_variant else {}
    prompt_warn = [r for r in prompt_rows if not r.get("template_matches_local_schema")]
    metric_fail = [r for r in metric_rows if not r.get("metric_mapping_pass")]
    direct = []
    blocked = []
    for audit in task_audits:
        task = audit["task"]
        p_ok = all(r.get("template_matches_local_schema") for r in prompt_rows if r["task"] == task)
        m_ok = all(r.get("metric_mapping_pass") for r in metric_rows if r["task"] == task)
        (direct if p_ok and m_ok else blocked).append(task)
    lines = [
        "# Summary for PROPER-style Prompt Baseline Reproduction",
        "",
        f"Local LaMP data can be used to reproduce the prompt-based baseline structure, with task-specific caveats.",
        f"Local LaMP-2 variant: {l2.get('detected_variant')}.",
        "If local LaMP-2 differs from PROPER LaMP-2M movie-tagging, we can still reproduce the prompt-based baseline structure on local LaMP-2, but should not directly compare absolute scores against PROPER LaMP-2M.",
        "",
        f"Prompt template fixes needed: {', '.join(r['task'] for r in prompt_warn) if prompt_warn else 'none'}.",
        f"Metric mapping fixes needed: {', '.join(r['task'] for r in metric_fail) if metric_fail else 'none'}.",
        f"Tasks ready for full_kv prompt baselines without template/metric changes: {', '.join(direct) if direct else 'none'}.",
        f"Tasks requiring manual fix before main run: {', '.join(blocked) if blocked else 'none'}.",
        "",
        "Recommended next stage: run LaMP-1/2/3/4/5/7 x no_profile/ICL/RAG/PAG x full_kv only after applying the listed prompt/metric fixes. Results for matching local schemas can be treated as same-structure reproduction; results for variant-shifted tasks should be reported as local-schema reproduction, not direct score replication.",
    ]
    return "\n".join(lines) + "\n"

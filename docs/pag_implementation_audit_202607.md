# PAG Implementation Audit

## Background

This audit reviews the current `pag` baseline after the passing 500-sample full_kv main run. It does not run model inference and does not invoke any KV compression policy.

## Current PAG Code Path

LaMP-2 history -> `profile_generation.py::build_profile_prompt` -> Qwen/heuristic profile text -> `outputs/profile_cache/LaMP-2/user_profiles.jsonl` -> `pag.py::build_pag_baseline_prompt` -> `prompt_templates.py::build_pag_prompt` -> final prompt -> Qwen2.5-7B-Instruct generation under full_kv.

Key implementation facts:

- `pag` resolves to `build_pag_baseline_prompt(..., use_rag=False)`.
- `pag` does not use retrieved history; only `pag_rag` calls `retrieve_history`.
- In the main config, `pag_history_mode` is not explicitly set, so `pag.py` defaults to `truncated` history.
- Therefore current `pag` is `profile + truncated/all user history`, not profile-only.
- Profile generation can call the configured LLM when cache is missing, but LaMP-2's profile prompt asks for only `most popular category: <category>`.
- The current LaMP-2 profile therefore encodes a majority-label prior, not a rich topic/category behavior summary.

## LaMP-2 Profile Quality

- Profiles checked: 30 sampled from 500; full duplicate ratio 0.3980.
- Majority-label-only ratio in sample: 1.0000.
- Topic preference ratio in sample: 0.0000.
- Label distribution ratio in sample: 0.0000.
- Confusable-category ratio in sample: 0.0000.

The profile cache is non-empty and task-specific, but for LaMP-2 it is intentionally very short. It should not be described as a complete user preference or behavior-pattern summary.

## LaMP-2 Prompt Quality

- Prompt records checked: 20 records, 10 unique prompts estimated.
- Section order pass rate: 1.0000.
- Contains user history rate: 1.0000.
- Avg profile tokens: 4.00; avg history tokens: 612.10.
- Explicit profile-use instruction rate: 0.0000.
- Gold leakage count: 0.

The tail task instruction and candidate labels are formatted correctly. The profile appears before a long user-history block and is not explicitly emphasized in the task instruction.

## Error Analysis

- PAG prediction == user majority label: 0.6340.
- Gold == user majority label: 0.6520.
- PAG accuracy when gold == majority: 0.8374.
- PAG accuracy when gold != majority: 0.4770.
- RAG correct when PAG wrong: 0.3056.
- PAG correct when RAG wrong: 0.2126.

RAG is stronger because it retrieves history matched to the current article. Current PAG compresses the user's history into a weak majority prior and then appends long history, which is less targeted than BM25 retrieval.

## Alignment with PROPER / Tan-style PAG

paper_alignment: partial / uncertain

Current PAG is not a faithful full implementation of rich profile-augmented generation as described in PROPER/Tan-style prompt baselines if those baselines rely on expressive natural-language user profiles. For LaMP-2, current PAG is better described as a lightweight majority-label profile prior plus truncated user history. It can still be called a profile-augmented prompt variant if reported honestly, but it should not be presented as a rich LLM-generated user-profile baseline.

## Naming Recommendation

Recommendation: D/E.

- Keep the current behavior as `majority_profile_pag` or `weak_profile_pag` in ablations/documentation.
- Add a stronger `rich_profile_pag` before making paper claims about PAG as a prior-work-style profile baseline.
- Distinguish `profile_only_pag` from `profile_plus_history_pag`; current `pag` is profile plus history.

Conservative paper wording:

> For classification tasks, our current PAG implementation uses a lightweight label-prior profile derived from user history. This serves as a weak profile-based baseline rather than a full LLM-generated profile baseline.

## Whether to Proceed to KV Compression

proceed_to_kv: yes_after_minor_fix

Reason: no leakage or prompt-template failure was detected, and the implementation is explainable. However, before using PAG results as a paper baseline, rename/document the current variant as weak/majority-profile PAG or add a richer PAG ablation.

## Recommended Next Step

Run a small LaMP-2 full_kv-only ablation, not KV compression:

| Task | Methods | Samples | KV | Purpose |
|---|---|---:|---|---|
| LaMP-2 | no_profile / rag / majority_profile_pag / rich_profile_pag / profile_only_pag | 100 | full_kv | isolate PAG definition and profile strength |

Minimum code design for `rich_profile_pag`: generate LaMP-2 profiles with top categories and counts/proportions, representative historical article snippets per category, a note not to ignore current article content, and possible mixed/confusable categories. Keep this separate from the current majority-profile variant.

## Audit Artifacts

- `outputs/proper_prompt_baselines_fullkv_main_202607081036/audits/lamp2_pag_profile_audit.md`
- `outputs/proper_prompt_baselines_fullkv_main_202607081036/audits/lamp2_pag_profile_audit.json`
- `outputs/proper_prompt_baselines_fullkv_main_202607081036/audits/lamp2_pag_prompt_audit.md`
- `outputs/proper_prompt_baselines_fullkv_main_202607081036/audits/lamp2_pag_error_analysis.md`

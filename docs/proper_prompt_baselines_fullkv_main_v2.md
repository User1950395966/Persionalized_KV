# PROPER-style Prompt Baselines Full-KV Main v2

This stage freezes the PROPER-style prompt-based personalization baseline under `full_kv` after the PAG implementation audit and v2 fix.

The v1 `pag` implementation is retained as `majority_profile_pag`, a weak majority-prior profile baseline. It should not be described as faithful prior-work PAG.

The v2 `proper_style_pag` implementation approximates the PAG baseline described in PROPER Appendix A.2: an LLM-generated user profile summarizing user preferences and behavior patterns, combined with top-1 retrieval augmentation.

We implement the PROPER/Tan-style PAG approximation using Qwen2.5-7B-Instruct as the local profile generator, instead of Vicuna-7B, due to the current local model environment.

This v2 full_kv table is the reference condition for later KV robustness analysis.

## Why v2 Replaces v1

The v1 table used `pag` for a lightweight profile prior. The PAG audit showed that this method was not a faithful prior-work-style profile-augmented generation baseline. It usually produced short profiles such as `most popular category: X` on LaMP-2, and it mixed that weak profile with truncated/all history.

v2 separates the two concepts:

- `majority_profile_pag`: retained v1 behavior as a weak profile-prior ablation.
- `proper_style_pag`: rich LLM-generated profile plus top-1 BM25 retrieved history item plus current task.

## Experiment Matrix

Tasks:

- LaMP-1: Personalized Citation Identification
- LaMP-2: Local Article/News Category Classification
- LaMP-3: Personalized Product Rating
- LaMP-4: Personalized News Headline Generation
- LaMP-5: Personalized Scholarly Title Generation
- LaMP-7: Personalized Tweet Paraphrasing

Methods:

- `no_profile`
- `icl_recent`
- `rag`
- `majority_profile_pag`
- `proper_style_pag`

KV mode:

- `full_kv` only

This stage is not KV compression. KV compression policies such as `window_kv`, `streamingllm_approx`, and `h2o_shared` are intentionally not used or modified.

## Task Semantics

LaMP-1 history/profile can summarize historical paper titles, abstracts, research topics, and paper metadata. It must not fabricate historical citation decisions.

LaMP-2 remains the local Article/News Category Classification variant, not PROPER LaMP-2M movie tagging.

LaMP-3 uses MAE as the main metric. MAE is lower-is-better, so `personalization_gain = no_profile_mae - current_mae`.

LaMP-7 uses tweet paraphrasing, not next-tweet generation.

## Slurm Submission

Main v2 larger-sample run:

```bash
sbatch scripts/submit_proper_prompt_baselines_fullkv_main_v2.sh
```

Full dev run:

```bash
MAX_SAMPLES=0 sbatch scripts/submit_proper_prompt_baselines_fullkv_main_v2.sh
```

By-task resource-isolated run:

```bash
sbatch scripts/submit_proper_prompt_baselines_fullkv_main_v2_by_task.sh
```

## Output Structure

The main v2 run writes to:

`outputs/proper_prompt_baselines_fullkv_main_v2_YYYYMMDDHHMM/`

Expected files:

- `metrics.csv`
- `summary.csv`
- `proper_style_prompt_baseline_table_v2.md`
- `proper_style_prompt_baseline_table_v2.csv`
- `run_manifest.json`
- `run_status.json`
- `profile_cache_check.json`
- `profile_quality_check.json`
- `pag_v2_alignment_check.md`
- `pag_v2_alignment_check.json`
- `reproducibility_check.md`
- `reproducibility_check.json`
- `predictions/<task>/<method>__full_kv.jsonl`
- `debug_prompts/<task>/<method>__full_kv_examples.jsonl`

## Later KV Work

The v2 full_kv table is only the reference condition for later KV robustness analysis. Later KV method selection should not include `window_kv`; it should only consider KV policies that are suitable for the paper baseline suite.

# PROPER-style Prompt Baselines under Full-KV

This stage freezes the PROPER-style prompt-based personalization baseline under full_kv.
KV compression policies such as window_kv, streamingllm_approx, and h2o_shared are intentionally not used in this stage.
The resulting full_kv table will serve as the reference condition for later compression_drop and robustness analysis.

## Stage Scope

This is the main prompt-based baseline reproduction stage after the 100-sample sanity run. It runs prompt-based personalization only:

- no_profile
- ICL using recent history examples
- RAG using BM25-retrieved user history
- PAG using cached/generated natural language user profiles

It does not implement OPPU, PER-PCS, MTA, PROPER, PEFT, LoRA, adapters, pag_rag, or new KV methods.

## Difference from 100-sample Sanity

The previous sanity run verified templates, leakage checks, LaMP-1 history formatting, LaMP-3 metric direction, and full_kv-only execution on 100 samples.

This main run uses `configs/prompt_kv/proper_prompt_baselines_fullkv_main.yaml`, defaults to a larger 500-sample dev run, and can be switched to full dev with `MAX_SAMPLES=0` in the Slurm environment. Outputs include a manifest, final main table, predictions, debug prompts, profile cache checks, and reproducibility reports.

## Experiment Matrix

Tasks:

- LaMP-1: Personalized Citation Identification
- LaMP-2: Local Article/News Category Classification
- LaMP-3: Personalized Product Rating
- LaMP-4: Personalized News Headline Generation
- LaMP-5: Personalized Scholarly Title Generation
- LaMP-7: Personalized Tweet Paraphrasing

Methods:

- no_profile
- icl_recent
- rag
- pag

KV mode:

- full_kv only

## Task Semantics

LaMP-1 history is author historical paper content, such as title and abstract. It must not be formatted as historical citation decisions or selected citation labels.

LaMP-2 follows the local article/news category variant. It is not reported as PROPER LaMP-2M movie tagging and should not use movie-tag prompts.

LaMP-3 uses MAE as the main metric. MAE is lower-is-better, so personalization_gain is `no_profile_mae - current_mae`.

LaMP-7 uses tweet paraphrasing, not next-tweet generation.

## Slurm Submission

Main larger-sample run:

```bash
sbatch scripts/submit_proper_prompt_baselines_fullkv_main.sh
```

Full dev run:

```bash
MAX_SAMPLES=0 sbatch scripts/submit_proper_prompt_baselines_fullkv_main.sh
```

By-task submission for resource isolation:

```bash
sbatch scripts/submit_proper_prompt_baselines_fullkv_main_by_task.sh
```

The Slurm scripts print project root, config path, run id, output directory, task list, prompt methods, KV methods, model path, sample limit, seed, and Slurm job id.

## Output Structure

The main run writes to:

`outputs/proper_prompt_baselines_fullkv_main_YYYYMMDDHHMM/`

Important files:

- `metrics.csv`
- `summary.csv`
- `proper_style_prompt_baseline_table.md`
- `proper_style_prompt_baseline_table.csv`
- `run_manifest.json`
- `run_status.json`
- `profile_cache_check.json`
- `reproducibility_check.json`
- `reproducibility_check.md`
- `summary_notes.md`
- `predictions/<task>/<method>__full_kv.jsonl`
- `debug_prompts/<task>/<method>__full_kv_examples.jsonl`
- `debug_prompts/<task>_<method>.jsonl`

Each task also has a task directory containing method-level `predictions.jsonl`, `per_sample_stats.jsonl`, and `metrics.json` files.

## Reproducibility Check

The submit script runs:

```bash
python -m scripts.check_prompt_kv_reproducibility --output_dir <output_dir> --audit_dir outputs/data_audit/lamp_schema_audit_202607061803 --json_output <output_dir>/reproducibility_check.json --md_output <output_dir>/reproducibility_check.md --update_manifest
```

This check verifies full_kv-only execution, complete task/method coverage, no pag_rag, no compressed KV outputs, no_profile isolation, leakage checks, LaMP-1 formatting, LaMP-2 local variant naming, LaMP-3 metric direction, LaMP-7 paraphrasing, profile cache integrity, debug prompt presence, and manifest artifact paths.

## Manual Review Points

- Inspect a few LaMP-1 debug prompts to confirm historical paper title/abstract formatting remains readable.
- Inspect profile duplicate ratios, especially on short classification/rating profiles.
- Treat LaMP-2 as local article/news category reproduction; do not compare absolute scores to PROPER LaMP-2M movie-tagging.
- Use this full_kv table as the reference for later robustness and compression_drop analysis only after the reproducibility check passes.

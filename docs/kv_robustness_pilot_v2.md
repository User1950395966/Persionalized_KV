# KV Robustness Pilot v2

## Scope

The frozen full-KV prompt baseline v2 is the anchor for this pilot:

`outputs/proper_prompt_baselines_fullkv_main_v2_202607101101`

It fixes the six LaMP tasks, five prompt methods, model settings, and 500-sample evaluation sets before cache policies are compared. The pilot asks: under the same personalized prompts and the same locked samples, how much do currently available KV policies change each method relative to the frozen full-KV score?

This pilot evaluates currently available approximate KV policies under the frozen v2 prompt baseline. It should not be reported as a strict reproduction of StreamingLLM or H2O.

The prompt methods are unchanged from frozen v2:

- `no_profile`: current task only.
- `icl_recent`: recent user-history examples.
- `rag`: BM25-retrieved user history without a generated profile.
- `majority_profile_pag`: weak majority-prior profile ablation.
- `proper_style_pag`: rich LLM-generated profile plus top-1 BM25 retrieval.

The runner reads the existing frozen profile caches. It does not regenerate profiles, alter prompt construction, or change PAG definitions.

## KV Policies

The matrix contains only `full_kv`, `streamingllm_approx`, and `h2o_shared`. `window_kv` is intentionally excluded from this paper-facing pilot because it does not fit the current experimental narrative.

`full_kv` is the unbounded cache reference used to verify that the pilot pipeline reproduces the frozen v2 score.

streamingllm_approx is a StreamingLLM-style approximation based on attention sinks plus recent tokens under HuggingFace KV pruning. It does not implement pre-RoPE key caching or rolling positional re-indexing.

h2o_shared is an H2O-style shared heavy-hitter policy. It should be reported as an H2O-style shared policy unless a later strict implementation matches the original paper more closely.

A later strict reproduction stage should separately implement and validate strict StreamingLLM and strict H2O before paper-final experiments.

The pilot reuses the existing defaults: `kv_budget=1024`, `sink_size=4`, `heavy_ratio=0.5`, and `recent_ratio=0.5`. For `streamingllm_approx`, `recent_size` is derived as `kv_budget - sink_size` when it is not explicitly configured. For `h2o_shared`, the budget is split by the heavy and recent ratios. The manifest records the effective settings per policy.

## Reference Alignment

The runner obtains the ordered `sample_id/user_id` pairs from every frozen v2 prediction file and requires the five reference methods to agree. It then loads the current data and reorders it by that reference manifest. A task cannot run if a reference sample is absent, duplicated, or has a changed target/query fingerprint.

For each task and method, the pilot runs `full_kv` again. Its main score is compared with the frozen v2 reference at `full_kv_score_tolerance=0.0001`. A mismatch makes `kv_reproducibility_check` fail, and compressed-policy results must not be interpreted. The first ten debug prompts per task/method are also compared with the frozen v2 debug prompts.

## Drop Definitions

For higher-is-better metrics such as Accuracy and ROUGE-L:

```text
compression_drop = frozen_full_kv_score - compressed_kv_score
relative_drop = compression_drop / abs(frozen_full_kv_score)
```

For LaMP-3, where MAE is lower-is-better:

```text
compression_drop = compressed_kv_mae - frozen_full_kv_mae
relative_drop = compression_drop / abs(frozen_full_kv_mae)
```

`drop > 0` means compression hurts, `drop ~= 0` means the result is robust at this budget, and `drop < 0` is marked `needs_manual_inspection`. A zero denominator produces an empty relative drop rather than a division error.

LaMP-3 personalization gain remains `no_profile_mae - current_mae`; it is distinct from compression drop.

## Submission

From the project root:

```bash
sbatch scripts/submit_kv_robustness_pilot_v2.sh
```

The optional `scripts/submit_kv_robustness_pilot_v2_by_task.sh` helper submits task-scoped recovery jobs. Those outputs are diagnostic/recovery runs and are not a replacement for the single complete six-task pilot table.

## Outputs

Each submission creates `outputs/kv_robustness_pilot_v2_YYYYMMDDHHMM/` without changing the frozen v2 output. Important files are:

- `sample_manifests/`: locked ordered reference samples and fingerprints.
- `predictions/`, task-method-policy output directories, per-sample generation stats, and KV stats.
- `debug_prompts/`: prompt references for every task, method, and policy.
- `kv_robustness_table.md` and `.csv`: the 6 x 5 x 3 matrix.
- `compression_drop_table.md` and `.csv`: compressed-policy drops anchored to frozen v2.
- `method_robustness_summary.md` and `policy_summary.md`: descriptive aggregates.
- `run_manifest.json`: configuration, source caches, sample manifests, Slurm id, policy parameters, and output paths.
- `kv_reproducibility_check.md` and `.json`: required alignment and semantic checks.

Inspect any `needs_manual_inspection` row, partial/no-compression-triggered policy status, negative drop, full-KV alignment failure, failed task-method-policy record, or prompt-reference mismatch before drawing conclusions.

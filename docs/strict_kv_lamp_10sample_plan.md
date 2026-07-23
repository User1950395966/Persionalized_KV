# Strict KV 10-sample LaMP Sanity Plan

## Purpose

This stage is named **10-sample LaMP sanity**. It validates the end-to-end strict KV candidate path on at most ten fixed valid samples per LaMP task. It is not a task named LaMP-10, not a full LaMP experiment, and not a paper-final comparison.

The shared tokenwise Qwen backend runs `full_kv_strict_backend`, `streamingllm_strict_candidate`, and `h2o_strict_candidate`. They share model weights, tokenizer, raw prompt, prompt token IDs, greedy decoding, batch size one, stopping condition, seed, parser, metric, and generation loop. Only cache retention and H2O score state differ.

## Reused Frozen Path

The runner reuses the validated v2 mainline instead of building a second LaMP evaluator.

| Concern | Reused entry point |
|---|---|
| Frozen task and method configuration | `scripts/run_proper_prompt_baselines_fullkv_main_v2.py` |
| Frozen sample lock and reference validation | `scripts/run_kv_robustness_pilot_v2.py` |
| Prompt construction | `src/prompt_baselines/prompt_baseline_registry.py` |
| Task instruction and history formatting | `src/prompt_baselines/prompt_templates.py` |
| Cached rich profiles | `src/prompt_baselines/profile_generation.py` |
| Data loading | `src/data/lamp_loader.py` |
| Parsing and metric direction | `src/evaluation/metrics.py` |
| Frozen metric implementation | `scripts/run_proper_prompt_baselines_fullkv_sanity.py` |

A local frozen v2 reference is supplied through `FROZEN_V2_REFERENCE_ROOT`. It is a prompt/sample anchor and a diagnostic backend anchor, not the direct strict compression reference.

## Scope

Tasks are LaMP-1, LaMP-2, LaMP-3, LaMP-4, LaMP-5, and LaMP-7. Initial prompt methods are `no_profile`, `rag`, and `proper_style_pag`.

- LaMP-1 is citation identification. Frozen history formatting forbids fabricated historical citation decisions and keeps current candidate labels separate.
- LaMP-2 remains local article/news category classification.
- LaMP-3 uses MAE and is lower-is-better.
- LaMP-4 and LaMP-5 use generation metrics with ROUGE-L main metric.
- LaMP-7 remains tweet paraphrasing.

`no_profile` has no history/profile injection. `rag` has retrieval but no generated profile. `proper_style_pag` keeps the frozen rich profile plus top-1 retrieval behavior.

## Sample Manifest

The data-derived local selection manifest is supplied through `STRICT_KV_LAMP_10SAMPLE_MANIFEST` and is intentionally excluded from Git. It locks the selected frozen-v2 samples and its hash is recorded in local run artifacts.

All policies consume the same manifest. Missing or changed samples are hard failures. If a task has fewer than ten valid frozen samples, its actual count is reported without switching split, duplicating samples, or policy-specific resampling.

## Reference And Delta

`full_kv_strict_backend` is the only direct strict compression reference.

For accuracy and ROUGE-L:

`compression_delta = compressed_score - strict_full_score`

For LaMP-3 MAE:

`compression_delta = strict_full_score - compressed_score`

Positive means compressed better, zero means unchanged, and negative means compression worse. The separately reported backend diagnostic is:

`backend_delta = strict_full_score - frozen_sdpa_anchor_score`

It must never be merged into compression delta.

## Stages

### Stage A: dry-run validation

Loads data, frozen locks, profile caches, tokenizer, prompts, parser/metric metadata, and manifest. It never loads the full Qwen model. It checks frozen prompt-debug equality, task semantics, leakage, prompt length, profile definitions, and manifest hash.

### Stage B: single-case smoke

Runs one fixed `LaMP-2` / `rag` / manifest-index-zero sample across all three policies only after a successful Stage A.

### Stage C: 10-sample LaMP sanity

An explicit later Slurm invocation runs every configured task/method with at most ten manifest samples and all strict policies. The submission script refuses this stage unless `CONFIRM_10SAMPLE_SANITY=1` is given after smoke review.

## Outputs

A timestamped root `outputs/strict_kv_lamp_10sample_<timestamp>/` includes resolved config, manifest and hash, dry-run report, smoke report where applicable, per-policy JSONL under `per_sample/`, traces, aggregates, backend delta, compression delta, Markdown report, readiness, failures, Slurm context, and an end-to-end checker.

Each row has prompt and token trace, gold/current input, candidate labels where appropriate, history count, generated text/tokens, parse state, metric contribution, cache/eviction details, strict-full divergence, memory/runtime, StreamingLLM retention, H2O score diagnostics, selected positions, and explicit false fallback flags.

## Readiness

Historical `READY_FOR_LAMP10` is retained for artifact compatibility and maps to `READY_FOR_10SAMPLE_LAMP_SANITY`. New outputs use the unambiguous name. A passed Stage C can reach only `READY_FOR_STRICT_VALIDATION`.

This stage cannot unlock `strict_streamingllm` or `strict_h2o`, and cannot set `STRICT_REPRODUCTION_READY`.

## Pass Criteria

The checker requires policy sample/prompt/token alignment, strict tokenwise backend use, no fallback, correct LaMP-3 direction, parser/metric execution, StreamingLLM sink/recent retention, nonempty finite nonzero variable H2O scores, budget compliance, no cache errors, and for Stage C at least some compression and multi-eviction cases.

Later work still needs H2O side-channel numerical validation, longer-context stability validation, StreamingLLM paper-algorithm audit, H2O paper-algorithm audit, and a formal strict reproduction audit.

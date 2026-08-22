# Stage C.0 Read-Only Audit Summary

Audit date: 2026-08-10 (Asia/Hong_Kong)  
Project: `/home/xiaopli2/rzh/model_lamp/`  
Authoritative snapshot: `project_snapshot_20260729_baseline_to_innovation.md`  
Audit scope: repository and artifact inspection only

No baseline files were modified during the audit. No tests, model inference, GPU generation, or Slurm submission were run.

## 1. Current State

```text
PROJECT_PHASE = STAGE_C_METHOD_INNOVATION
GIT_HEAD = e0795fed46cac265f85b2fc21ab10f3311723ed7
FORMAL_3500_RUN_PILOT = COMPLETE_AND_SEALED
STAGE_A = COMPLETE
STAGE_B1R_ARTIFACT_LAYER = SEALED
STAGE_B3_ACCEPTANCE = ACCEPTED_AFTER_VALIDATOR_CORRECTION
BASELINE_FULL_DATA_RESULTS_COMPLETE = false
```

The current Git HEAD exactly matches the snapshot. All ten formal-pilot `records.jsonl` files still match their hashes in the Stage A integrity seal, covering 3,500 unique canonical records.

The key frozen roots are present:

- prompt baseline v2;
- formal strict-KV pilot and Stage A seal;
- Stage B protocol freeze;
- Stage B.2C profile acceptance seal;
- Stage B.1R full-universe artifacts;
- Stage B.3 preflight and validator-correction acceptance;
- Stage B.4 submission audit and prepared full-data root.

## 2. Baseline Freeze Status

```text
BASELINE_FREEZE_STATUS = PASS_WITH_KNOWN_PREEXISTING_DIRTY_WORKTREE
```

The worktree is not clean. Three tracked baseline-era scripts are modified:

```text
scripts/prepare_strict_kv_method_specific_pilot_batch.py
scripts/run_strict_kv_lamp_10sample.py
scripts/submit_strict_kv_method_specific_pilot_dual_gpu.sh
```

Their current diff size, `359 insertions / 4 deletions`, was already recorded by the frozen Stage B.4 `git_state.json` on 2026-07-29. There is no evidence that these are post-snapshot changes.

The corrected validator remains unchanged:

```text
src/stage_b3/postrun_validator_v2.py
SHA256 = 5b371d89c9b5f81e15b8cfd2b35259d225d38dd93ecd09bf4736811d201ea1d9
```

The Stage A v1 seal verification is `PASS`, the Stage B.1R manifest reports `STAGE_B1R_ARTIFACT_LAYER_SEALED`, and the Job 4967 read-only revalidation is `PASS`.

## 3. Current Server Differences

Several operational fields have advanced or become stale since the snapshot. They were not repaired during the audit.

1. The full-data chain has progressed beyond the snapshot's initial Job 4978 state. Local chain records show shards `0..30` completed and validated, or `31/57` shards.
2. The successor log identifies Job 5091 for shard 31. Direct `squeue` and `sacct` verification was unavailable because the execution environment could not access the Slurm socket.
3. The full-data run is still incomplete and must not be used as a frozen Stage C.0 evidence source.
4. The chain preparation `submission_manifest.json` still says `PREPARED_NOT_SUBMITTED`, although live chain state and logs show that execution started. This is stale preparation metadata.
5. The live `chain_state.json` reports `successor_index=31`, but its stored manual-resume command incorrectly contains `CHAIN_INDEX=7`. The actual successor log is for shard 31.
6. The formal-pilot root `readiness.json` remains at `BATCH_3_SUBMITTED`, while the later Stage A seal proves that all 3,500 records completed. The Stage A seal is the stronger authority.

Because the full-data root is still changing, Stage C.0 analysis should use the sealed formal pilot, Stage A, Stage B.1R, and accepted Stage B.3 artifacts only.

## 4. Available Stage C.0 Evidence

### Available

- Formal-pilot raw and rendered prompts.
- Frozen prompt token IDs.
- Task, method, sample, policy, and budget metadata.
- StreamingLLM and H2O retained layouts and evicted positions.
- Position traces and H2O retention events.
- Budgets 96, 192, and 384 for `rag` and `proper_style_pag`.
- Paired strict-full prediction agreement and generated-token agreement.
- Metric contribution, invalid-prediction status, and compression telemetry.
- Stage B.1R frozen prompt text and token arrays for `no_profile`, `icl_recent`, `rag`, and `proper_style_pag`.
- Frozen retrieval, ICL, profile, candidate-space, and prompt-builder provenance.

### Partially Available

- Formal-pilot prompts contain `region_token_counts`, but not region-to-token-index spans.
- H2O traces contain score summaries and selection results, but not raw attention vectors or matrices.
- Stage B.3 provides 384-budget traces for all four prompt methods, but only for 60 logical units.
- Exact character boundaries can be recovered from frozen structural markers and dependencies, but exact token-index alignment still requires a new fail-closed validation step.

### Not Available

- Saved Q vectors or K vectors.
- Quest-like current-query-conditioned page scores.
- Personalization-anchor page criticality.
- Query/persona Top-K overlap and rank-correlation results.
- Coverage-oracle selection results.
- A complete and sealed Stage B.4 full-data result set.

## 5. Semantic-Region Mapping Constraint

The existing `src/kv/diagnostics/regions.py` cannot be used directly for the new Stage C.0 annotation contract because it:

- invokes tokenizer encoding again to obtain offset mappings;
- supports `no_profile`, `rag`, and `proper_style_pag`, but not `icl_recent`;
- does not turn the already saved pilot region counts into frozen token-index spans.

The Stage C.0 mapper must therefore be additive and must:

1. use frozen token IDs without re-tokenizing the prompt;
2. decode and align those IDs against the frozen rendered prompt;
3. use exact structural components and unique markers rather than fuzzy matching;
4. reconstruct the entire prompt exactly from annotated components;
5. fail closed when a boundary cannot be proven;
6. record prompt, token, builder, tokenizer, and dependency hashes in every annotation artifact.

## 6. Missing Evidence and Scientific Limits

Diagnostic A, region-conditioned retention, is feasible offline after exact token-region mapping is validated.

Diagnostics B and C cannot reconstruct Quest-like query criticality from existing artifacts. H2O score summaries describe historical attention accumulation and selection behavior; they are not reusable Q/K tensors or current-query page scores.

Diagnostic D depends on the page-criticality signal from Diagnostic B. It should compare matched-budget selection oracles only after that signal is available.

The 3,500-run formal pilot covers only `rag` and `proper_style_pag`. It cannot by itself support an equally strong claim across all four personalization methods. Stage B.3 adds limited four-method evidence at budget 384. The incomplete full-data chain must not be mined mid-run.

Any association between region loss and output degradation must be described as correlation, not as a causal eviction mechanism.

## 7. Proposed Stage C.0 Analysis Plan

1. Freeze a Stage C.0 input manifest containing the paths and hashes of every sealed input artifact. Exclude the live Stage B.4 root.
2. Build and validate task-aware semantic-region annotations from frozen prompt text and token IDs.
3. Analyze the complete predeclared formal-pilot sample set for region-conditioned retention at prompt end and generation start.
4. Report both layer-by-KV-head entry-weighted retention and token-level union/intersection summaries, because H2O has different layouts across heads and layers.
5. Associate retention with paired agreement, task-metric delta, invalid predictions, and compression status using stratified descriptive statistics and uncertainty estimates.
6. Before any GPU work, freeze the deterministic diagnostic subset, anchor definitions, page size, aggregation rules, and leakage audit.
7. Compute Quest-inspired page criticality only after separate GPU authorization.
8. Compare matched-budget `QUERY_TOPK`, `REGION_BALANCED_TOPK`, and `QUERY_PLUS_COVERAGE` diagnostic oracles without generation.
9. Issue separate H1-H4 verdicts and a final GO/NO-GO decision. Stop before Stage C.1 method design.

## 8. Planned Additive Files

```text
docs/stage_c/stage_c0_read_only_audit.md
docs/stage_c/stage_c0_region_taxonomy.md
docs/stage_c/stage_c0_evidence_matrix.md
docs/stage_c/stage_c0_query_vs_persona_analysis.md
docs/stage_c/stage_c0_hypothesis_verdict.md

src/kv_innovation/analysis/artifact_audit.py
src/kv_innovation/analysis/semantic_regions.py
src/kv_innovation/analysis/retention.py
src/kv_innovation/analysis/criticality.py
src/kv_innovation/analysis/anchors.py
src/kv_innovation/analysis/coverage_oracles.py

scripts/stage_c/run_stage_c0_offline.py
scripts/stage_c/run_stage_c0_query_forward.py

tests/kv_innovation/test_semantic_regions.py
tests/kv_innovation/test_retention.py
tests/kv_innovation/test_criticality_oracles.py

outputs/stage_c0_*/
```

No existing baseline file is planned for modification.

## 9. GPU Requirement

```text
GPU_REQUIRED_FOR_DIAGNOSTICS_B_AND_C = true
GPU_AUTHORIZED = false
```

Proposed bounded diagnostic request:

```text
EXACT_SAMPLE_COUNT = 50
TASKS = LaMP-1, LaMP-2, LaMP-3, LaMP-5, LaMP-7
METHODS = rag, proper_style_pag
SELECTION = 5 deterministic samples per task-method cell
PAGE_SIZE = 16 frozen prompt tokens
MODEL_ACTION = prompt prefill/forward only
GENERATION = none
EXPECTED_GPU_MEMORY = approximately 18-22 GiB
MINIMUM_GPU_MEMORY = 24 GiB
EXPECTED_RUNTIME = approximately 30-60 minutes on one comparable GPU
```

Expected outputs are a sealed subset manifest, page-score arrays, concentration metrics, semantic-region page assignments, and runtime telemetry. They must not contain generated predictions or use gold, strict-full answers, compressed answers, task metrics, or correctness labels for selection.

This GPU diagnostic requires separate explicit authorization. No Slurm job should be submitted as part of the offline Stage C.0 implementation approval.

## 10. Audit Stop Point

```text
READ_ONLY_AUDIT = COMPLETE
ADDITIVE_STAGE_C0_IMPLEMENTATION = NOT_STARTED
GPU_FORWARD = NOT_AUTHORIZED
STAGE_C1_METHOD_DESIGN = NOT_STARTED
```

# Stage C.0-A.1 and C0-B Protocol Freeze Completion Report

This file is the Markdown form of the final handoff.

## Required Status

```text
STAGE_C0_A1_CLARIFICATION = COMPLETE
C0_A1_STATUS = COMPLETE
COMPRESSION_TAXONOMY_STATUS = PASS
DECODE_ONLY_COUNT = 36
NULL_METRIC_MISSINGNESS_STATUS = STRATUM_CONCENTRATED
TOTAL_TOKEN_ACCOUNTING_COVERAGE = 1.0
EXACT_UNAMBIGUOUS_ATTRIBUTION_RATE = 0.9954654366
BOUNDARY_AMBIGUOUS_RATE = 0.0045345634
H2O_PROFILE_POSITION_VERDICT = POSITION_PARTIALLY_EXPLAINS
H1_STATUS = PARTIALLY_SUPPORTED
H1_STATUS_CHANGED = false
H4_STATUS = PARTIALLY_SUPPORTED
H4_STATUS_CHANGED = false

STAGE_C0_B_PROTOCOL_FREEZE = COMPLETE
C0_B_PROTOCOL_STATUS = FROZEN
B1_CONTEXT_COUNT = 50
B2_PREREGISTERED_CONTEXT_COUNT = 200
B1_B2_SELECTION_STATUS = PASS_FROZEN_OUTCOME_BLIND
GQA_MAPPING_STATUS = PASS
LEAKAGE_AUDIT_STATUS = PASS
BASELINE_FILES_MODIFIED = false
GPU_USED = false
SLURM_SUBMITTED = false
```

`DECODE_ONLY` means sealed `ever_compressed=true`, `prefill_compressed=false`, `decode_compressed=true`, with prompt not over budget, zero prefill eviction, and positive decode eviction. It is a subset of actually compressed. The 36 records are all LaMP-7 PAG at budget 384, split 18/18 across H2O and StreamingLLM. C0-A semantic retention is measured at prompt end/generation start, so it cannot explain their later decode eviction.

All 21 null metric contributions are LaMP-3 RAG StreamingLLM parsed-invalid records (13/5/3 at budgets 96/192/384); strict-full disagreement remains available. No imputation was performed.

All 396,069 tokens are accounted for, but 1,796 are boundary ambiguous. `CURRENT_CONTENT ↔ OUTPUT_CONSTRAINT` accounts for 360 formal-pilot ambiguities and requires fractional/exact-only sensitivity in future interpretation.

H2O's paired PAG profile-layout advantage is +0.1745 overall in prefill-compressed pairs. It remains positive in early/middle/late position tertiles but ranges from +0.2189 to +0.1153 and varies strongly by budget; position partially, not fully, explains the descriptive pattern.

## Frozen B Protocol

```text
CURRENT_QUERY_ANCHOR = exact CURRENT_QUERY (LaMP-1) or CURRENT_CONTENT (others)
PROFILE_ANCHOR = exact USER_PROFILE, PAG only
HISTORY_ANCHOR = exact RETRIEVED_HISTORY
CONSTRAINT_ANCHORS = instruction, candidate/label when present, output constraint; kept separate
QK_REPRESENTATION_SPACE = POST_ROPE_SHARED_GENERATION_BOUNDARY
QK_SENSITIVITY = PRE_ROPE_POSITION_FREE
PAGE_SIZE_PRIMARY = 16
PAGE_SIZE_SENSITIVITY = 32, 64
ANCHOR_PAGE_AGGREGATION_PRIMARY = MAX_OVER_ANCHOR_TOKENS
LAYER_HEAD_AGGREGATION_PRIMARY = mean mapped Q heads -> mean KV groups -> mean 28 layers
H2_PRIMARY_ENDPOINTS = Top-10% Jaccard, Spearman
H3_PRIMARY_ENDPOINTS = normalized entropy, effective page fraction
PROTOCOL_SHA256 = a3f9d6c1fe827669e8321d00bcbfe891b9d23d6231945cdc1f71300e9aa49ab4
```

## GPU B1 Readiness

```text
STAGE_C0_B_GPU_B1_READINESS = READY_FOR_USER_AUTHORIZATION
GPU_JOB_NOT_SUBMITTED = true
EXACT_SAMPLE_COUNT = 50
GPU = 1 × >=24 GiB (40 GiB recommended)
EXPECTED_PEAK = 18--24 GiB
EXPECTED_RUNTIME = 30--60 min; 90 min conservative walltime
EXPECTED_OUTPUT = 189--337 MiB compressed
OUTPUT_ROOT_TEMPLATE = outputs/stage_c0_b_gpu_b1_<timestamp>/
```

Acceptance: 50 contexts complete, all frozen hashes pass, 10 task-method-cell equivalence checks pass, all Q/K dimensions/GQA mappings match, page distributions are finite and normalized, schema complete, and no generation or forbidden evidence source is used.

## Stop Point

```text
STAGE_C0_B_GPU_B1 = NOT_STARTED
STAGE_C0_B_GPU_B2 = NOT_STARTED
STAGE_C1_METHOD_DESIGN = NOT_STARTED
GPU_AUTHORIZED = false
SLURM_SUBMITTED = false
```

Output root: `/home/xiaopli2/rzh/model_lamp/outputs/stage_c0_b_protocol_freeze_20260811_021020/`.

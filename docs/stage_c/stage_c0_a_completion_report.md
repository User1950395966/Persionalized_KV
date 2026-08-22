# Stage C.0-A Offline Evidence Mining Completion Report

本文件是本轮最终回复的 Markdown 版本。

## Required Status

```text
PROJECT_PHASE = STAGE_C_METHOD_INNOVATION
CURRENT_STAGE = STAGE_C0_A_OFFLINE_EVIDENCE_MINING
STAGE_C0_A_STATUS = COMPLETE

INPUT_SEAL_STATUS = PASS
INPUT_MANIFEST_ENTRY_COUNT = 3884
REGION_MAPPING_STATUS = PASS
FORMAL_PILOT_ANALYZED_RECORD_COUNT = 3500
FORMAL_PILOT_ANALYZED_CONTEXT_COUNT = 500
FORMAL_COMPRESSED_POLICY_RECORD_COUNT = 3000
ACTUALLY_COMPRESSED_COUNT = 2772
NO_COMPRESSION_COUNT = 228
DECODE_ONLY_COUNT = 36

REGION_ANNOTATION_COVERAGE = 1.0
ANNOTATED_FROZEN_TOKEN_COUNT = 396069
BOUNDARY_AMBIGUOUS_TOKEN_COUNT = 1796
BOUNDARY_AMBIGUOUS_RATE = 0.004535
EXPLICIT_NFC_NORMALIZATION_PROMPT_COUNT = 1
TASK_METHOD_POLICY_BUDGET_COVERAGE = 60/60

INVALID_ANALYSIS_STATUS = PASS_WITH_PARTIAL_ASSOCIATION_AND_UNDERPOWERED_STRATA
FORMAL_COMPRESSED_INVALID_COUNT = 206
PARSER_EXECUTION_ERROR_COUNT = 0
STAGE_B3_SANITY_STATUS = PASS_SANITY_ONLY

FROZEN_TOKEN_IDS_MODIFIED = false
FROZEN_PROMPTS_MODIFIED = false
BASELINE_FILES_MODIFIED = false
GOLD_USED_FOR_SELECTION = false
PREDICTION_USED_FOR_SELECTION = false
METRIC_USED_FOR_SELECTION = false
LIVE_STAGE_B4_RESULTS_USED = false
GPU_USED = false
SLURM_SUBMITTED = false
```

## Verdict

```text
H1_STATUS = PARTIALLY_SUPPORTED
H4_STATUS = PARTIALLY_SUPPORTED
H2_STATUS = NOT_TESTED
H3_STATUS = NOT_TESTED
STAGE_C0_B_GPU_DIAGNOSTIC_RECOMMENDATION = CONDITIONAL_GO
```

H1 的主要支持来自 LaMP-3 相对稳定的 region-outcome associations，以及 H2O/Streaming 在 profile、history、
current input 和 constraint regions 上不同的 layout coverage。它不能升级为 `SUPPORTED`，因为 retention 与
position/prompt length 强混杂，且 LaMP-1 association 基本不成立。

H4 的支持来自 LaMP-2 PAG@96 和 LaMP-3 RAG@96 的 invalid-vs-valid region retention differences。
它只能是 partial：LaMP-1 高 invalid cells 没有稳定 region-loss signal，大多数 H2O invalid strata underpowered，
且 observational association 不能证明 causation。

## Key Scientific Findings

- StreamingLLM position-retention Spearman ρ 为 `0.739/0.874/0.847`（budget 96/192/384），
  semantic interpretation 必须控制 positional consequence。
- H2O 112-layout coverage 是必要解释量；union/intersection 单独使用都会误导。
- LaMP-1 RAG@96 中 Streaming current-query retention高于 H2O，但 strict-full agreement明显更差，
  否定“current query retained more ⇒ quality better”的简单故事。
- LaMP-3 对 rating scale、current review、output constraint 的 retention association最稳定。
- H2O 的 profile coverage advantage 在 PAG 中可重复，但不能单独解释所有 H2O quality advantage。
- 21 条 compressed records 的 metric contribution 为 sealed `null`；没有插补，metric association 对其保持 missing。

## Artifacts

主 output root：

`/home/xiaopli2/rzh/model_lamp/outputs/stage_c0_a_offline_20260811_002307/`

关键文件：

- `input_seal/input_manifest.json`，SHA256 `ef79acf734fd589c1ef925a85dc64dae535ecfa27c7416dd84763c32d2a8ade1`
- `annotations/token_region_annotations.jsonl.gz`
- `tables/region_retention_matrix.{csv,json}`
- `tables/region_retention_enrichment_matrix.{csv,json}`
- `tables/actually_compressed_quality_association.{csv,json}`
- `tables/valid_vs_invalid_region_retention.{csv,json}`
- `tables/h2o_vs_streaming_region_difference.{csv,json}`
- `tables/task_signature_observed_kv_topology.{csv,json}`
- `tables/stage_b3_four_method_sanity.{csv,json}`

Additive implementation：

- `src/kv_innovation/analysis/`
- `scripts/stage_c/run_stage_c0_offline.py`
- `tests/kv_innovation/`
- `docs/stage_c/`

Validation：标准库 `unittest` 15/15 PASS；所有 Python files 通过 `py_compile`。

## Stop Point

```text
STAGE_C0_A_OFFLINE_EVIDENCE_MINING = COMPLETE
STAGE_C0_B_QUERY_PERSONA_GPU_DIAGNOSTIC = NOT_STARTED
STAGE_C1_METHOD_DESIGN = NOT_STARTED
GPU_AUTHORIZED = false
```

本轮在此停止。没有实现 Quest/QK、anchor、coverage oracle 或最终 KV method。

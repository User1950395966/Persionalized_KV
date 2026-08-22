# Stage C.0-A Invalid Prediction Analysis

```text
PARSER_EXECUTION_ERRORS = 0
FORMAL_COMPRESSED_PARSED_BUT_INVALID = 206
STAGE_A_ALL_RECORD_INVALID = 207
INVALID_IN_STRICT_FULL = 1
ALL_COMPRESSED_INVALIDS_IN_ACTUALLY_COMPRESSED_STRATUM = true
```

206 条 compressed invalid 按 task 为 LaMP-1 `141`、LaMP-2 `41`、LaMP-3 `24`；按 policy
为 StreamingLLM `188`、H2O `18`。这与 Stage A 的结论一致：invalid 是 sealed model behavior，
不是 parser execution failure，也没有在 Stage C 中重解释或修复。

## Supported Descriptive Cells

valid/invalid 两组都至少 10 contexts 的 execution cells 只有 5 个；对应 32 个 region rows。
其余 202 个 region comparisons 标记为 `UNDERPOWERED`。

最清晰的 associations：

| Cell | Region | INVALID − VALID retention | Bootstrap 95% CI |
|---|---|---:|---:|
| LaMP-2 PAG / Streaming @96 | candidate/label | -0.118 | [-0.154, -0.076] |
| LaMP-2 PAG / Streaming @96 | current content | -0.140 | [-0.256, -0.020] |
| LaMP-2 PAG / Streaming @96 | structural delimiter | -0.045 | [-0.064, -0.024] |
| LaMP-3 RAG / Streaming @96 | candidate/rating scale | -0.746 | [-0.869, -0.610] |
| LaMP-3 RAG / Streaming @96 | current review | -0.422 | [-0.593, -0.252] |
| LaMP-3 RAG / Streaming @96 | output constraint | -0.761 | [-0.849, -0.657] |
| LaMP-3 RAG / Streaming @96 | system/task instruction | -0.267 | [-0.321, -0.210] |
| LaMP-3 RAG / Streaming @96 | retrieved history | -0.031 | [-0.047, -0.017] |

LaMP-1 不支持稳定的 within-cell region-loss explanation。特别是 RAG/Streaming 的 candidates、
query 与 output tail 通常固定全保留，而 invalid 仍达到 34/37/42（budget 96/192/384）；
history 又接近固定全丢失，因而没有足够 within-cell retention variance 解释哪些 sample invalid。

## Verdict Boundary

H4 只能是 `PARTIALLY_SUPPORTED`：LaMP-2 PAG@96 与 LaMP-3 RAG@96 出现明确、方向一致的
region-retention differences，consistent with region-specific failure vulnerability；LaMP-1 没有稳定关联，
H2O invalid strata 多数不足 10，且全部分析是 observational association，不是 controlled eviction experiment。

结构化结果：`outputs/stage_c0_a_offline_20260811_002307/tables/valid_vs_invalid_region_retention.{csv,json}`。

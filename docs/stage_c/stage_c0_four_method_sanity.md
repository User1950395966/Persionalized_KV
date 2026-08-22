# Stage B.3 Four-Method Sanity

```text
EVIDENCE_SCOPE = STAGE_B3_FOUR_METHOD_SANITY_ONLY
JOB = 4967
BUDGET = 384
CONTEXTS = 60
RECORDS = 180
COMPRESSED_POLICY_RECORDS = 120
SAMPLES_PER_TASK_METHOD = 3
STATUS = PASS_SANITY_ONLY
```

该 evidence 与 formal pilot 严格分开，不合并估计 effect size。

## Directional Checks

- `no_profile` 大多未触发 compression；仅 LaMP-5 为每个 policy `1/3` compressed。
- `icl_recent` 的 compressed counts（每 policy）按 LaMP-1/2/3/5/7 为 `3/1/2/3/0`，
  与 history-bearing prompts 更容易超过或最终达到 budget 的方向一致。
- `rag` 对应 `3/1/2/3/0`；`proper_style_pag` 五个 task 均为 `3/3`。
- LaMP-1 RAG 中 H2O strict-full agreement `3/3`，StreamingLLM `1/3`；LaMP-1 ICL 为 `3/3` vs `2/3`。
- LaMP-3 ICL 为 H2O `3/3` vs Streaming `2/3`。LaMP-5 各 method 方向混合，PAG 中 Streaming `1/3`
  而 H2O `0/3`，不能宣称 H2O 普遍占优。

这些结果仅说明四方法 annotation/retention adapter 可运行，并提供与 formal 部分方向相符或相反的
小样本检查。`n=3`、budget-only-384 与大量 no-compression cells 禁止 strong generalization。

结构化结果：`outputs/stage_c0_a_offline_20260811_002307/tables/stage_b3_four_method_sanity.{csv,json}`。

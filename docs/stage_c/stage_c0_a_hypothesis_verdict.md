# Stage C.0-A Hypothesis Verdict

## H1

```text
H1_STATUS = PARTIALLY_SUPPORTED
```

Evidence：

- task-method-policy-budget 的 region retention topology 明显不同；60/60 formal cells 完整覆盖。
- LaMP-3 的 candidate/current/output/history retention 与 strict-full agreement 呈跨多个 sufficiently-powered
  cells 的一致正 association；LaMP-1 对应 associations 接近 0，LaMP-5 较弱，LaMP-7 稀疏。
- H2O 与 StreamingLLM 对 profile/history/current-input 的 layout coverage 差异可重复；H2O 的优势不是
  统一的 current-query retention advantage。
- budget progression 与 quality 非单调，尤其 LaMP-1 RAG/Streaming，支持 task × method × policy interaction。

Limitations：

- association 不是 utility 的 controlled causal identification。
- StreamingLLM region retention 与 position 高度相关；H2O 也含 recency，semantic 与 positional effect 未分离。
- RAG/PAG prompt length 和 layout 不同；formal 主证据不含 no_profile/icl_recent 大样本。
- generation exact agreement 有 floor effect，部分 cells 即使 n=50 也 outcome-group underpowered。

Sample scope：500 formal contexts、3,000 compressed-policy records、5 tasks、2 methods、2 policies、3 budgets；
另有 60-context Stage B.3 sanity only。GPU inference required：`false`。

## H4

```text
H4_STATUS = PARTIALLY_SUPPORTED
```

Evidence：

- 206 条 compressed `parsed_but_invalid_prediction` 全部属于 Stage A `ACTUALLY_COMPRESSED`；parser errors 为 0。
- LaMP-2 PAG/Streaming@96 的 invalid outputs 具有较低 candidate/current retention。
- LaMP-3 RAG/Streaming@96 的 invalid outputs 在 rating scale、current review、output constraint、instruction
  和 history 上均有较低 retention，bootstrap interval 多数不跨 0。

Limitations：

- LaMP-1 的高 invalid cells 没有 within-cell region-retention association；很多 region retention 几乎固定。
- 234 invalid comparison rows 中只有 32 rows 的 valid/invalid 两组均至少 10 contexts。
- H2O invalid 数仅 18，分层后大多 underpowered。
- 没有 controlled region eviction intervention，不能使用“caused failure”。

Sample scope：formal compressed records only；Stage B.3 invalid 不并入主推断。GPU inference required：`false`。

## H2 / H3

```text
H2_STATUS = NOT_TESTED
H3_STATUS = NOT_TESTED
```

本轮没有 Q/K、Quest page score、query/persona anchor、page size 或 coverage oracle。region association 不能替代
`query relevance != personalization relevance` 或 concentration-vs-coverage 的直接检验。

## Recommendation

```text
STAGE_C0_B_GPU_DIAGNOSTIC_RECOMMENDATION = CONDITIONAL_GO
```

理由：H1/H4 提供足够但不充分的 offline signal，值得用预先冻结、gold/prediction/metric-blind 的小型 QK
diagnostic 直接测试 H2/H3；但 position confounding 和 LaMP-1/H4 negative evidence 不允许跳到 Stage C.1。
`CONDITIONAL_GO` 仅是研究建议，不代表 GPU authorization。下一步必须先单独冻结 subset、anchor、layer/head
aggregation、page size 与 leakage protocol，再向用户申请 GPU forward 授权。

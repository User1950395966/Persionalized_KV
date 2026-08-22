# Stage C.0-A Offline Evidence

主证据：sealed formal 3,500-run pilot。主统计单位是 sample/context；layer、KV head、token
从未作为独立 observations。所有 association 是探索性描述，不是因果结论。

## Population

```text
FORMAL_RECORDS = 3500
FORMAL_CONTEXTS = 500
COMPRESSED_POLICY_RECORDS = 3000
ACTUALLY_COMPRESSED = 2772
NO_COMPRESSION = 228
DECODE_ONLY = 36
TASK_METHOD_POLICY_BUDGET_CELLS = 60/60
PRIMARY_METHODS = rag, proper_style_pag
POLICIES = StreamingLLM, H2O
BUDGETS = 96, 192, 384
```

## Retention Topology

1. StreamingLLM 显示强 positional signature。跨 task-method-region cells，normalized position 与
   retention 的 Spearman ρ 在 budget 96/192/384 分别为 `0.739/0.874/0.847`。
   因此 tail-side `CURRENT_*` 或 `OUTPUT_CONSTRAINT` 高 retention 不能解释为 semantic awareness。
2. H2O 也含 recency component，但位置相关性较弱或不同：`0.321/0.648/0.754`。
3. H2O 的 112 layouts 不能压成单一 token set。LaMP-1 PAG@192 的 profile mean layout coverage
   是 `0.211`，但 token union coverage 是 `0.917`、intersection 是 `0`；这是 distributed
   cross-layout coverage，而不是“profile 整体被保留/丢弃”。
4. StreamingLLM 在低 budget 的 PAG prompt 中几乎完全丢失 profile/history；H2O 保留少量但分布式
   coverage。H2O−Streaming 的 mean profile-retention difference 在 LaMP-1 PAG@384 为 `+0.375`
   (bootstrap 95% CI `[0.336, 0.413]`)，LaMP-5 PAG@384 为 `+0.351`
   (`[0.324, 0.375]`)。
5. H2O 并不总是保留更多 current input。LaMP-1 RAG@96 中 StreamingLLM current-query retention
   约 `1.000`，H2O 仅 `0.027`，但 strict-full prediction agreement 是 `11/50` vs `37/50`。
   这说明 H2O 优势不能被“保留 current query 更多”这一单变量解释。

## Task-Conditioned Outcome Associations

下表只汇总 agreement/disagreement 两组都至少 10 contexts 的 `DESCRIPTIVE` cells；effect 是
`mean retention(agreement) - mean retention(disagreement)`。

| Task | 主要 region pattern | Consistency |
|---|---|---|
| LaMP-1 | 各 region mean effect 约 `-0.009..0` | 5 cells/region 左右，无 CI 稳定排除 0；大量 Streaming failures 发生在几乎固定 retention pattern 下 |
| LaMP-2 | constraint/label signal 有方向但 cell 少 | `OUTPUT_CONSTRAINT` mean `+0.114`，仅 1/2 cells CI>0；其余混合 |
| LaMP-3 | candidate/current/output/history 同向正 association | candidate `+0.412` (3/4 CI>0)，current `+0.243` (3/4)，output `+0.284` (4/4)，history `+0.159` (3/4) |
| LaMP-5 | current/history 有较弱正 association | current `+0.105` (2/3 CI>0)，history `+0.134` (1/3)；低预算 exact-agreement 存在 floor effect |
| LaMP-7 | evidence 稀疏 | system instruction `+0.127` (2/2 CI>0)，其他 region 多数不稳定或无变异 |

LaMP-3 的 metric-preservation rank association 也最一致：candidate/current/output 的 median
Spearman ρ 分别为 `0.383/0.314/0.306`。LaMP-5/7 的大多数 region median ρ 较弱。

## Policy and Method Interactions

- LaMP-3：H2O 在 6 个 method-budget cells 中 `300/300` 与 strict-full prediction agreement；
  StreamingLLM 为 `209/300`。Streaming 的 rating-scale、current review 与 output constraint
  retention 与 agreement 同向关联。
- LaMP-1 RAG：Streaming agreement 随 budget 96→192→384 为 `11→9→7/50`，invalid 为
  `34→37→42/50`；H2O agreement 为 `37→49→50/50`。这不是单调“更多 token 更好”的关系。
- RAG 与 PAG 的 prompt lengths 本身差异很大。例如 LaMP-1 mean token count 为
  `1264.6` vs `602.7`，LaMP-5 为 `1387.2` vs `713.1`；method comparisons 必须承认长度和位置混杂。
- H2O 的 profile/history coverage 在一些 H2O-only-agreement contexts 中更高，但并非普遍解释。
  例如 LaMP-5 PAG@384 H2O profile coverage 更高，prediction agreement仅 `13/50` vs `12/50`，
  mean metric delta反而为 `-0.031` vs `-0.009`。

## Scientific Boundary

这些结果支持“task × method × policy × budget 的 observed retention/outcome pattern 不统一”，
但不能证明 semantic region eviction 导致 failure。prompt structure、region length、position、policy mechanics
和 exact-agreement floor effects 仍然混杂。H2/H3 所需的 query/persona QK criticality 完全没有在本轮计算。

Primary structured artifacts：

- `tables/region_retention_matrix.{csv,json}`
- `tables/region_retention_enrichment_matrix.{csv,json}`
- `tables/actually_compressed_quality_association.{csv,json}`
- `tables/h2o_vs_streaming_region_difference.{csv,json}`
- `tables/task_signature_observed_kv_topology.{csv,json}`

均位于 `outputs/stage_c0_a_offline_20260811_002307/`。

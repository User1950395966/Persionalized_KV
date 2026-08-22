# Stage C.0-B Page Criticality Protocol

Formal name: `QUEST_INSPIRED_ANCHOR_CONDITIONED_PAGE_CRITICALITY`. This is not a Quest reproduction: it diagnoses anchor-conditioned relevance over a frozen prompt, while Quest performs decode-time sparse page access with full KV retained.

## Pages

Pages start at frozen token index 0. Primary size is 16; sensitivity sizes are 32 and 64. The final partial page is kept. Size-32/64 key bounds are composed from adjacent size-16 bounds, so no extra forward is needed.

Every page stores token start/end, full fractional semantic composition, ambiguous fraction, and absolute/relative distance metadata. A display-only primary region may be shown but never replaces composition.

## Bound And Normalization

For each layer, mapped query head, KV head, and page:

```text
U(p,q) = sum_d max(q_d * K_min[p,d], q_d * K_max[p,d])
```

The 128 dimensions and GQA mapping are validated against Qwen. Raw scores may be negative. The fixed page-mass transformation is stable float32 `softmax(U / sqrt(128))`; no result-dependent shift or clipping is allowed.

Primary token aggregation is max over anchor tokens before page softmax. Sensitivity is mean. Seven mapped query-head distributions are averaged within each KV group, four KV-group distributions within layer, and 28 layer distributions globally. Raw layer/KV-group/page data remain stored. Fixed layer blocks are early 0--8, middle 9--18, late 19--27.

## Analysis-Only Oracles

- `QUERY_TOPK`: descending current-query score.
- `REGION_BALANCED_TOPK`: fixed greedy equal-target fractional coverage across personalization, current input, task constraint, and other macro-regions.
- `QUERY_PLUS_COVERAGE`: `ceil(K/2)` query-top pages; remaining slots greedily cover personalization/current-input/task-constraint.

All use matched page counts at 5%, 10%, and 20%, minimum one page. They evaluate retained criticality mass and semantic/joint coverage only; no generation or quality outcome is permitted.

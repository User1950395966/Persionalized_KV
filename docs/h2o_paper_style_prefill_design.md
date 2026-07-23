# H2O Paper-Style Prefill Design

## Scope

This document fixes one algorithmic boundary in `h2o_strict_candidate`: prompt
tokens must remain available until the complete prompt attention statistics are
accumulated and the initial heavy/recent selection is made. It does not change
the prompt, parser, metric, decode score collector, Qwen GQA mapping, or formal
registry names.

Primary evidence is the local H2O paper, especially Sections 3.2 and 4.1,
Appendix A, Appendix B.2, Appendix C.9, and Appendix D.6. Appendix A states that
prefill `compute_attention()` returns the complete prompt K/V and then `select`
keeps `K` heavy hitters plus `K` recent tokens when the prompt is at least
`2K`. Decode iterations subsequently replace cache entries recurrently.

## Paper semantics and conservative choices

1. **Heavy-hitter score.** H2O ranks tokens by cumulative normalized attention
   probability mass. Raw QK logits are not the score.
2. **Prompt importance.** The paper describes accumulated attention scores
   within attention blocks and Appendix A selects after full prefill attention.
   The implementation therefore sums each key's causal softmax probability over
   every valid prompt query token.
3. **First pruning.** Initial pruning occurs exactly once, after the final
   prompt query has contributed its attention row. No irreversible prompt
   eviction is allowed before that boundary.
4. **Recent region.** For a prompt longer than the budget, the recent region is
   the last `recent_budget` logical prompt positions. Heavy candidates exclude
   those positions.
5. **Which prompt attention.** The selected definition is all causal prompt
   query-to-history attention rows, not only the final prompt query. This is the
   definition consistent with the paper's accumulated attention observations
   and full-prefill `select` skeleton.
6. **Sum versus mean over query tokens.** Scores are summed. Appendix B.2 reports
   that dividing by the number of opportunities (averaged attention) degraded
   results. No age normalization is applied.
7. **Across prompt queries.** Yes. Each valid prompt query contributes one
   normalized causal attention row.
8. **Across attention heads.** The original paper works at attention-head
   granularity. Qwen2.5 has GQA, so the seven query heads mapped to one physical
   KV head are averaged after softmax. Scores are not accumulated across
   unrelated KV-head groups.
9. **Qwen GQA mapping.** Contiguous query-head groups use the model's
   `num_attention_heads / num_key_value_heads` mapping. Mean aggregation is a
   Qwen-specific adaptation and is not directly specified by H2O.
10. **Layer/head independence.** Scores and initial selection are independent
    for every transformer layer and physical KV head. No shared indices exist.
11. **Prefill/decode state.** Retained cumulative prompt scores are gathered
    with the same indices as K, V, and logical positions. Decode adds the next
    query contribution to these retained scores and initializes the appended
    token with its current-query mass.
12. **Prompt within budget.** No K/V is removed. Score state is initialized at
    the prompt boundary, and recurrent eviction can begin only after a later
    appended token exceeds the budget.
13. **Prompt above budget.** All prompt rows are accumulated first. One bulk
    initial selection is then performed and reduces each layer/head layout to
    `heavy_budget + recent_budget` entries.
14. **Chunked equivalence.** Query chunks use the same Qwen RoPE-transformed Q/K,
    scale, causal/padding masks, per-row softmax, GQA mean, and query-dimension
    sum. Chunk size changes only scheduling. The integrated tokenwise backend is
    the `query_chunk_size=1` case and retains full prompt K/V until selection.
15. **Remaining differences.** Qwen GQA mean reduction, batch-one execution,
    greedy decoding, Python tokenwise prefill, deterministic tie-breaking, and
    the absence of optimized cache kernels remain adaptations or engineering
    choices. They block a paper-exact systems claim.

## Items unresolved from the paper

- `UNRESOLVED_FROM_PAPER`: the paper does not define how GQA query heads should
  map to fewer physical KV heads. The retained, previously validated option is
  mean softmax probability within each equal-size query-head group.
- `UNRESOLVED_FROM_PAPER`: the pseudocode does not prescribe deterministic tie
  handling. The implementation uses descending score followed by ascending
  logical position and reports ties; it never relies on an implicit `topk`
  index order.
- `UNRESOLVED_FROM_PAPER`: the paper does not specify chunked-prefill numerical
  precision. The implementation computes score logits and softmax in float32
  and validates chunked results against an explicit float32 reference. The
  validation uses the configured elementwise contract
  `abs(candidate-reference) <= atol + rtol * abs(reference)` because different
  query chunk sizes change float32 summation order. It also reports the maximum
  absolute error and maximum elementwise tolerance ratio; the latter must be at
  most one.
- `UNRESOLVED_FROM_PAPER`: padding-query contribution is not described. The
  conservative reference gives invalid/padded query rows zero contribution and
  masks invalid keys. The strict runtime remains batch one without padding.

## State machine

```text
prompt tokenwise forward, full K/V retained
  -> accumulate each complete causal attention row
  -> final prompt row observed
  -> validate [layer, kv_head, prompt_position] score state
  -> one per-layer/per-KV-head heavy/recent selection
  -> synchronized K/V/score/logical-position gather
  -> decode current-query score collection
  -> cumulative retained-score update plus appended-token score
  -> one recurrent eviction per overflowing layer/head
```

The final prompt query is accumulated once in prefill and is not replayed at
the first decode step. The first generated token is chosen from the final prompt
logits; only feeding that generated token creates the first decode score row.

## Modes and naming

- `paper_style_full_prompt` is the only default for
  `h2o_strict_candidate`.
- `online_tokenwise_legacy` preserves the job-4598 behavior for explicit
  regression comparisons. It requires an opt-in guard and must be reported as
  `h2o_online_prefill_legacy_candidate`.
- `strict_h2o` remains rejected. `STRICT_REPRODUCTION_READY` remains false.

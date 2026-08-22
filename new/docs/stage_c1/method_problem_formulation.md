# Stage C1 Method Problem Formulation

## Go / No-Go

`STAGE_C1_GO = true`

Reason: C0-B2 formally supports the restricted H2 diagnostic (`H2 =
SUPPORTED`) and partially supports H3 (`H3 = PARTIALLY_SUPPORTED`). The H3
personalization-entropy contrast is near zero with a confidence interval
crossing zero, so the primary method is continuous shared/complementary
allocation. A hard concentration/coverage router is not the primary method.

## Evidence Boundary

B2 establishes anchor-conditioned page-ranking differences, not causal KV
utility. The controlled intervention must therefore test whether the proposed
retention set changes generation fidelity at a matched actual KV budget.

Confirmatory evidence used for design:

- Query-Profile minus Query-History alignment: Jaccard `-0.055595`
  (95% CI `[-0.099518, -0.008614]`), Spearman `-0.121848`
  (95% CI `[-0.132966, -0.110753]`).
- Early minus Late Query-Persona alignment: Jaccard `+0.214322`
  (95% CI `[+0.181033, +0.246848]`), Spearman `+0.154014`
  (95% CI `[+0.141315, +0.166182]`). This is a candidate layer ablation,
  not a primary layer policy.
- PRE-RoPE minus POST-RoPE alignment: Jaccard `-0.167999`
  (95% CI `[-0.201180, -0.135141]`). This supports a representation
  sensitivity check, not a causal interpretation.
- Distributed minus localized entropy/effective-fraction: Query
  `+0.026514/+0.034086`; personalization composite `+0.000151/+0.016454`.
  The entropy result is not stable for personalization, so no binary router.

## Selection Objective

For one context, let `P` be the fixed page universe and `B` the actual page
budget. Let `C` be protected core pages, `q(p)` current-query utility,
`h(p)` retrieved-history utility, and `g(p)` global-profile utility. Every
utility is a page probability mass from the frozen C0-B diagnostic, normalized
over the same page universe.

The selected set must satisfy:

```text
C subset S subset P
|S| = min(B, |P|)
```

For a candidate page `p`, define selected-set marginal utility:

```text
Delta_q(p | S) = q(p) / (1 + sum_{i in S} q(i))
Delta_h(p | S) = h(p) / (1 + sum_{i in S} h(i))
Delta_g(p | S) = g(p) / (1 + sum_{i in S} g(i))
```

The primary policy scores only the marginal complements after protected core
and shared query-persona pages have been accounted for:

```text
u(p | S) =
  max(Delta_q(p | S), Delta_h(p | S), Delta_g(p | S))
```

The `max` is a utility envelope, not a learned or hand-weighted linear score:
it prevents a page supported by one decomposed personalization signal from
being discarded merely because another signal is diffuse. A deterministic
lexicographic tie-break is `(descending u, descending q+h+g, ascending page_id)`.

Define persona mass `p` as `h` for RAG and `(h+g)/2` for PAG, and define the
continuous overlap coefficient:

```text
O_qp = sum_p min(q(p), p(p))
```

The implementation uses a two-pass greedy selection with no tuned threshold:

1. Add protected core pages.
2. Allocate `round((B-|C|) * O_qp)` remaining slots to highest-overlap pages
   (`shared utility`), using `min(q,p)` as the overlap score.
3. Fill the remaining capacity by the marginal envelope `u(p | S)`.

The shared pass is not an independent persona bucket. A page is selected only
once, and all subsequent gains are conditioned on the current set. This is the
operational form of `|S_core union S_q union S_p| <= B`.

## Representation Decomposition

`RETRIEVED_HISTORY` and `USER_PROFILE` stay separate. For RAG, `g(p)` is
absent and the profile branch is explicitly marked `NOT_APPLICABLE`; it is not
silently replaced by history. For PAG, both branches are present. The
offline intervention reports query, history, and profile coverage separately.

## Protected Core

Protected semantics are the union of pages with any nonzero fractional
composition in `SYSTEM_OR_TASK_INSTRUCTION`, `OUTPUT_CONSTRAINT`, or
`CANDIDATE_OR_LABEL_SPACE`, plus the page containing the first current-input
anchor token. A page is protected once, even if several regions overlap it.

This is deterministic, gold-blind, and derived only from frozen semantic
annotations. If `|C| > B`, the context is marked `CORE_OVERFLOW` and the
policy returns the deterministic top-`B` protected pages by constraint mass;
the intervention must report this rather than silently exceeding budget.

The current-input support page is a minimum reservation, not protection of the
entire query. This preserves a meaningful fixed-budget comparison.

## Actual KV Budget

Offline selection uses `B=16` base pages for a 256-token-equivalent page
budget in the intervention abstraction. The selected-page count is exactly
`min(B, N_pages)`; no policy may return fewer pages by accident. The later GPU
adapter must map the same selected token positions to every physical KV group
and preserve the existing model/tokenizer/generation contracts.

# Stage C.0-A.1 Annotation Coverage Clarification

The following terminology is frozen:

```text
TOTAL_TOKEN_ACCOUNTING_COVERAGE = accounted frozen tokens / all frozen tokens
EXACT_UNAMBIGUOUS_REGION_ATTRIBUTION_RATE = tokens with one exact region and exact UTF-8 boundaries / all tokens
BOUNDARY_AMBIGUOUS_RATE = ambiguous tokens / all tokens
```

Across formal pilot plus accepted Stage B.3 sanity annotations:

```text
TOTAL_TOKEN_ACCOUNTING_COVERAGE = 1.0
TOTAL_TOKEN_COUNT = 396069
EXACT_UNAMBIGUOUS_TOKEN_COUNT = 394273
EXACT_UNAMBIGUOUS_REGION_ATTRIBUTION_RATE = 0.9954654366
BOUNDARY_AMBIGUOUS_TOKEN_COUNT = 1796
BOUNDARY_AMBIGUOUS_RATE = 0.0045345634
```

Of the 1,796 ambiguous tokens, 1,644 cross semantic regions and 152 are within-region UTF-8 boundary ambiguity. `STRUCTURAL_DELIMITER` has weighted mass 17,121.908 tokens (4.323%); `OTHER` has zero mass. Fractional overlap preserves total accounting without pretending that a cross-boundary token has one exact label.

Requested critical pairs in the formal pilot:

- `CURRENT_QUERY ↔ CANDIDATE_OR_LABEL_SPACE`: 0;
- `USER_PROFILE ↔ RETRIEVED_HISTORY`: 0;
- `CURRENT_CONTENT ↔ OUTPUT_CONSTRAINT`: 360.

The last pair is systematically present: LaMP-2 has 37 per method, LaMP-3 has 44 per method, LaMP-5 has 49 per method, and LaMP-7 has 50 per method. Future region associations involving current content and output constraints must therefore retain fractional attribution or run an exact-token-only sensitivity. It is incorrect to describe the annotation as “100% exact semantic attribution.”

Structured authority: `outputs/stage_c0_b_protocol_freeze_20260811_021020/tables/c0_a1_boundary_ambiguity_distribution.{csv,json}`.

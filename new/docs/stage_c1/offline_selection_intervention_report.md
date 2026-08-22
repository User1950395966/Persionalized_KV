# Stage C1 Offline Selection Intervention Report

## Decision

```text
STAGE_C1_GO = true
```

The B2 confirmatory result was `H2 = SUPPORTED` and `H3 = PARTIALLY_SUPPORTED`.
The profile/history divergence and the depth/position sensitivities support a
shared-plus-complement mechanism, while the personalization entropy contrast
does not support a binary concentration/coverage router. The primary C1
candidate is therefore the continuous `full_shared_complement` policy. A
hard concentration/coverage policy and a layer-specific policy are not
implemented here.

The B2 evidence remains diagnostic rather than causal. This report measures
only offline page-set changes; it contains no generation or task-fidelity
claim.

## Frozen Inputs

- B2 job: `5163`
- B2 contexts: `200`
- B2 manifest SHA-256: `a8670ef1f8df7cdb73b3e201c6f429b8f288dd0df910b596e5fbf12185ccb9df`
- C0-B protocol SHA-256: `bd6286ab38de29a6dc7bed7591eccd6c295502f3d8c2c72b2f14b277602f02bc`
- Q/K space: `POST_ROPE_SHARED_GENERATION_BOUNDARY`
- Anchor aggregation: `MAX_OVER_ALL_EXACT_ANCHOR_TOKENS`
- Page size: `16`
- Requested page budget: `16`; effective budget is `min(16, page_count)` for
  contexts whose page universe is shorter than the requested budget.

The runner revalidated all 200 record hashes and NPZ hashes, 28 layers, four
KV groups, finite/nonnegative masses, per-layer normalization, and the B2
10/10 hook-equivalence gate. It read only page masses, page metadata, and
anchor indices. `gold_used = false`, `new_predictions = false`, and
`generation = false`.

## Policies

The offline comparison included the predeclared falsification policies:

```text
query_only_topk
history_only_topk
profile_only_topk       # PAG only; RAG is explicit NOT_APPLICABLE
naive_union_truncated
weak_weighted_score
shared_only
shared_plus_query_complement
shared_plus_persona_complement
full_shared_complement  # primary candidate
```

Every applicable policy selected a unique page set at its effective budget.
The primary policy protects the deterministic task-constraint core and the
minimum current-input support page, allocates measured overlap slots once,
then fills remaining slots by conditional query/history/profile utility.

## Primary Offline Result

For `full_shared_complement` across 200 contexts:

| Measure | Mean |
| --- | ---: |
| Jaccard with query-only Top-K | 0.7615 |
| Exact equality with query-only Top-K | 26 / 200 (13.0%) |
| Shared utility coverage | 0.9232 |
| Query complement coverage | 0.2534 |
| Persona complement coverage | 0.4034 |
| Protected Core coverage | 1.0000 |
| Semantic-region coverage | 0.9993 |
| Redundant query/persona-top selection rate | 0.8241 |

The new policy is therefore not functionally equivalent to query-only Top-K.
It retains most measured shared utility while exposing nonzero query and
persona complements. Profile-conditioned contexts show lower overlap with
query-only selection than RAG contexts in aggregate (`0.7395` vs `0.7834`),
consistent with the B2 profile/history decomposition. This is a selection
diagnostic, not evidence that profile pages cause better generation.

The complementary change is not uniform: full-policy query-only Jaccard is
lowest for LaMP-2 (`0.6617`) and highest for LaMP-7 (`0.9401`). These are
stratified diagnostics and were not used to tune the policy.

## Invariant and Leakage Checks

```text
200 B2 contexts consumed                         PASS
1700 selected policy rows + 100 RAG profile N/A   PASS
duplicate page IDs                                0
effective-budget violations                       0
Protected Core coverage violations                0
parent files modified                             false
Stage C1 GPU/generation started                   false
```

The `profile_only_topk` branch is intentionally absent for the 100 RAG
contexts rather than silently substituting retrieved history. No task-name
branch, gold field, prediction field, outcome, retrieval rerun, profile
regeneration, prompt rebuild, or retokenization is used.

## Pilot Boundary

The deterministic small-pilot manifest contains 100 contexts: the first 10
by frozen `cell_rank` in each of the 10 B2 task-method cells. Its selection is
outcome-blind and sealed separately. The offline result passes the selection
intervention gate and is eligible for scientific review before a small causal
GPU pilot. No GPU submission or generation experiment was started in this
round. A later pilot must retain the same prompts, token IDs, model,
generation configuration, parser, gold, metric, and actual matched KV budget.

## Artifacts

Authoritative offline output:

```text
new/outputs/stage_c1_offline_intervention_20260816_040626/
```

It contains `selection_rows.jsonl`, per-cell and overall summaries, the
integrity report, and the query-only comparison report. The small-pilot
manifest is:

```text
new/manifests/stage_c1/small_pilot_manifest.jsonl
```

Manifest SHA-256:

```text
48473f814ad51a4c19888f66ff65d7fe2b0bb9c7b52e3a3519ea9a7fb7b2171d
```

Parent files modified: `false`.

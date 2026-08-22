# Stage C0-B B1 Results

STATUS = COMPLETE_DISCOVERY_ONLY

AUTHORITATIVE_GPU_JOB = 5096

The repaired, preflight-sealed B1 runner completed all 50 preregistered contexts. The first context in every task-method cell passed ordinary-versus-hooked prefill equivalence: frozen IDs, final hidden states, cache shapes, 28-layer geometry, GQA mapping, and prompt-position semantics all matched. No generation or new predictions occurred.

## Validation

`B1_OUTPUT_VALIDATION_STATUS = PASS`

- 50/50 expected records and NPZ arrays were present.
- Every record hash matched its incremental NPZ artifact.
- Every array supplied 28 layers and 4 KV groups with finite, nonnegative mass and per-layer normalized mass.
- `HOOK_EQUIVALENCE_10_OF_10 = PASS`.

## B1 Primary Descriptives

Primary analysis is post-RoPE shared-generation-boundary, 16-token pages, MAX over all exact anchor tokens, and global 28-layer aggregation.

| Quantity | Observed B1 mean |
| --- | ---: |
| Query-personalization Top-10% Jaccard | 0.781 |
| Query-personalization Spearman | 0.904 |
| Query normalized entropy | 0.558 |
| Query effective page fraction | 0.210 |
| Personalization normalized entropy | 0.593 |
| Personalization effective page fraction | 0.234 |

The primary query and personalization rankings are measurably non-identical, while usually still highly aligned. Matched-anchor controls reveal a larger query-profile divergence than query-history divergence: mean Top-10% Jaccard is 0.664 versus 0.796, and mean Spearman is 0.831 versus 0.905. This is discovery evidence that the profile component is not fully reproduced by current-query criticality; it is not causal evidence of personalization utility.

## Sensitivity

The B1 signal is representation- and layer-sensitive. Pre-RoPE position-free sensitivity has mean Top-10% Jaccard 0.616 and Spearman 0.873. The fixed late-layer block has 0.666 and 0.792, compared with 0.834 and 0.947 in the early block. These are pre-registered sensitivities, not metrics chosen after inspection.

Criticality is concentrated for both anchors. Distributed tasks have only modestly higher average query entropy/effective fraction than localized tasks (0.570/0.222 versus 0.540/0.192); the corresponding personalization values are 0.598/0.243 versus 0.585/0.222. B1 is therefore sufficient to show that the measurements are feasible, but insufficient to make a task-family H3 claim.

## Verdict Boundary

`B1_H2_MECHANISM_VERDICT = SIGNAL_PRESENT`

`B1_H3_MECHANISM_VERDICT = SIGNAL_PRESENT`

The verdicts mean only that anchor-conditioned ranking divergence and concentration are measurable under the frozen protocol. They do **not** change the formal statuses:

```text
H2_STATUS = NOT_TESTED_PENDING_B2_CONFIRMATORY_DIAGNOSTIC
H3_STATUS = NOT_TESTED_PENDING_B2_CONFIRMATORY_DIAGNOSTIC
B2 = NOT_STARTED
STAGE_C1 = NOT_STARTED
```

The complete structured evidence is sealed at `outputs/stage_c0_b_b1_analysis_20260815_064627/`.

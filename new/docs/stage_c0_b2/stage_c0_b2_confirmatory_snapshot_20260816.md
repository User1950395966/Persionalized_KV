# Stage C0-B2 Confirmatory Snapshot

## Status

`STAGE_C0_B_GPU_B2 = COMPLETE_AND_VALIDATED`

- Slurm job: `5163`.
- Frozen B2 contexts: `200 / 200` across five tasks, two methods, and 20 contexts per cell.
- Records: `200 / 200`; derived NPZs: `200 / 200`; failures: `0`.
- Hook equivalence: `10 / 10 PASS`.
- All checked criticality masses were finite, nonnegative, and normalized per layer. Every record supplied 28 layers and four KV groups; every NPZ hash matched its record.
- Generation, new predictions, gold labels, evaluation metrics, and invalidity outcomes were not used.

The source run is `outputs/stage_c0_b2_20260815_preflight/`. The sealed
confirmatory analysis is `outputs/stage_c0_b2_confirmatory_v2_20260816/`,
whose analysis seal is
`13dc5048cbe2e32d04ecadc4eed088b025aa2901728bcb0acaff4006afee09c2`.

`outputs/stage_c0_b2_confirmatory_20260816/` is retained as a non-final
audit artifact. It used independent-arm resampling for Q1/Q3 even though the
same contexts are paired across those comparisons. No raw B2 artifact or
endpoint was changed; the v2 analysis corrects only that uncertainty
estimator and is the sole authoritative formal analysis.

## Frozen Contract

- Protocol SHA-256: `bd6286ab38de29a6dc7bed7591eccd6c295502f3d8c2c72b2f14b277602f02bc`.
- B2 manifest SHA-256: `a8670ef1f8df7cdb73b3e201c6f429b8f288dd0df910b596e5fbf12185ccb9df`.
- Primary: post-RoPE shared generation boundary, 16-token pages, max over exact anchor tokens, all 28 layers.
- Sensitivities: pre-RoPE position-free, mean exact-token aggregation, 32/64-token pages, and early/middle/late blocks.
- Statistical uncertainty: 1,000 context-level bootstrap replicates within task-method cells and equal cell weighting.

## Primary Results

| Quantity | Result |
| --- | ---: |
| Query-Personalization Top-10% Jaccard | 0.749738 |
| Query-Personalization Spearman | 0.894923 |
| Query normalized entropy | 0.562056 |
| Personalization normalized entropy | 0.595049 |
| Query effective page fraction | 0.210795 |
| Personalization effective page fraction | 0.234489 |

## Confirmatory Questions

| Question | Top-10% Jaccard contrast (95% CI) | Spearman contrast (95% CI) | Outcome |
| --- | --- | --- | --- |
| Q1: Query-Profile minus Query-History alignment | -0.055595 (-0.099518, -0.008614) | -0.121848 (-0.132966, -0.110753) | Replicates greater Profile divergence |
| Q2: Early minus Late alignment | +0.214322 (+0.181033, +0.246848) | +0.154014 (+0.141315, +0.166182) | Alignment decreases with depth |
| Q3: PRE-RoPE minus POST-RoPE alignment | -0.167999 (-0.201180, -0.135141) | -0.027494 (-0.033901, -0.021051) | Divergence increases position-free |

Q4, distributed minus localized:

| Anchor | Entropy contrast (95% CI) | Effective page fraction contrast (95% CI) |
| --- | --- | --- |
| Current Query | +0.026514 (+0.017593, +0.036376) | +0.034086 (+0.025063, +0.042740) |
| Personalization composite | +0.000151 (-0.006875, +0.006769) | +0.016454 (+0.008909, +0.024744) |

## Formal Labels

`H2 = SUPPORTED`

The B2 evidence supports the restricted diagnostic statement: current-query
representations do not completely reproduce page-criticality rankings induced
by personalization-region representations. This is not a causal retention
utility claim.

`H3 = PARTIALLY_SUPPORTED`

The query distribution is more diffuse for distributed tasks, and effective
page fraction is higher for both query and personalization composite. However,
the personalization-composite entropy contrast is essentially zero and its CI
crosses zero. A hard concentration/coverage routing threshold is therefore
not justified.

## Sensitivities

- PRE-RoPE: Jaccard `0.581739`, Spearman `0.867429`.
- Early: `0.854681`, `0.949637`; Middle: `0.681641`, `0.871351`; Late: `0.640359`, `0.795622`.
- Mean exact-token aggregation: `0.800689`, `0.954305`.
- 32-token pages: `0.834117`, `0.921481`; 64-token pages: `0.962988`, `0.962839`.

These are predetermined sensitivities, not new primary endpoints or policy
selection criteria.

## Decision Boundary

Stage C1 remains unstarted. If later authorized, the B2 result favors a
continuous shared-plus-complementary allocation candidate over a discrete
concentration/coverage router. It does not justify layer-specific retention
without an intervention study.

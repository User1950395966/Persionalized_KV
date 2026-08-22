# Stage C.0-A Task Signature × Observed KV Topology Matrix

Task signatures were declared before outcome interpretation and are analysis descriptors only, not routing rules.

| Task | Output / horizon | Personalization target | Declared locality / fragility | Observed offline evidence | Evidence strength |
|---|---|---|---|---|---|
| LaMP-1 | closed / short | topical preference | localized / high | H2O strongly outperforms Streaming in RAG despite retaining much less current query at low budget; within-cell region/agreement effects are near zero; Streaming invalid remains high with candidates/query/output retained | mixed; topology differs but utility localization is not identified |
| LaMP-2 | closed / short | topical + content preference | mixed-localized / high | PAG/Streaming@96 invalid associates with lower candidate/current retention; output/system signals appear in few cells; H2O usually has higher agreement | partial, cell-specific |
| LaMP-3 | bounded / short | preference calibration | distributed / high | candidate scale, current review, output constraint, history and instruction all show positive agreement associations; H2O 300/300 strict-full agreement vs Streaming 209/300 | strongest multi-region evidence |
| LaMP-5 | open / medium | mixed style + content | distributed-mixed / medium | current/history association is positive in some powered cells; profile coverage advantage does not consistently translate to metric advantage; exact-agreement floor at low budgets | partial and metric-sensitive |
| LaMP-7 | open / medium | style | distributed / medium | low-budget exact agreement often zero; 384 includes many no-compression contexts; system/history signals are sparse and current-content association weak | underpowered / limited |

## Interpretation

The matrix is consistent with task-dependent useful-KV topology, especially the contrast between LaMP-3's
multi-region calibration signature and LaMP-1's fixed-retention failure pattern. It does not establish the proposed
localized-vs-distributed theory as a causal fact. LaMP-1 is an important negative result: current-query retention alone
does not explain quality, and simple region totals cannot recover current-query criticality.

Structured source: `outputs/stage_c0_a_offline_20260811_002307/tables/task_signature_observed_kv_topology.{csv,json}`.

# Stage C1 Ablation Plan

## Offline First Round

Use all 200 sealed B2 contexts, but do not run generation. Every policy uses
the same page universe and matched budget `B=16`. Report:

- overlap with q, h, and g top-criticality sets;
- protected-core coverage;
- shared utility coverage;
- query/history/profile complement coverage;
- redundant selection rate;
- semantic-region coverage;
- exact budget utilization;
- Jaccard between the new policy and query-only Top-K.

The offline stage is a selection intervention, not a generation result.

## Small GPU Pilot (Not Submitted)

The proposed pilot manifest is deterministic and outcome-blind:

```text
tasks: LaMP-1, LaMP-2, LaMP-3, LaMP-5, LaMP-7
methods: rag, proper_style_pag
contexts per cell: 10
total contexts: 100
budget: 384 actual KV tokens, where feasible
conditions: strict-full, StreamingLLM, H2O, query-only, full_shared_complement
```

The first pilot must use the same frozen prompt/token inputs, model,
generation configuration, parser, gold, and metric as the strict-KV baseline.
It must not include a full-universe run. Submission requires a separate review
after offline intervention results.

## Primary Causal Endpoints (Freeze Before GPU)

- exact prediction match to strict-full;
- task metric delta from strict-full;
- first output divergence position;
- invalid-output rate where the existing parser contract applies.

The primary comparison is full_shared_complement versus query-only selection at
the same actual budget. Secondary comparisons are versus strict StreamingLLM,
strict H2O, and the predeclared falsification ablations.

## Stop Conditions

Stop before GPU if any policy violates budget, changes frozen inputs, uses
gold/outcomes, produces query-only-equivalent selection, or fails to expose
the predicted complements. Stop after the small pilot if paired fidelity shows
no evidence of benefit; do not tune on pilot outcomes.

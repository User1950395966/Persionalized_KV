# Stage C.0-B Frozen Protocol

```text
PROTOCOL_NAME = QUEST_INSPIRED_ANCHOR_CONDITIONED_PAGE_CRITICALITY
C0_B_PROTOCOL_STATUS = FROZEN
PROTOCOL_SHA256 = a3f9d6c1fe827669e8321d00bcbfe891b9d23d6231945cdc1f71300e9aa49ab4
```

This protocol directly diagnoses H2 and H3 with prompt-prefill Q/K representations. It is neither Quest reproduction, generation evaluation, nor a proposed KV method.

## Design

B1 is 5 tasks × 2 methods × 5 contexts = 50, for hook feasibility, score validity, storage/runtime, and discovery-only signal. B2 is pre-registered as 20 contexts × 10 cells = 200 for confirmatory diagnosis. The ordered pool and both manifests were sealed before B1.

Frozen primary choices:

```text
QK space = POST_ROPE_SHARED_GENERATION_BOUNDARY
position-free sensitivity = PRE_ROPE_POSITION_FREE
page size = 16; sensitivity = 32, 64
anchor token aggregation = MAX; sensitivity = MEAN
page mass = softmax(U/sqrt(128))
GQA = actual q_head // 7 mapping
head aggregation = mean mapped Q heads, then mean KV groups
layer aggregation = mean 28 layers plus fixed early/middle/late reports
H2 = Top-10% Jaccard + Spearman
H3 = normalized entropy + effective page fraction
```

The future output schema retains size-16 pre/post-RoPE key bounds and both pre-registered anchor-score aggregations in binary columnar form. This is sufficient to regroup pages at 32/64 and recompute frozen endpoints without retaining full Q/K tensors.

## Scientific Boundaries

- Anchor Q rebasing at first-generation position is a declared diagnostic adaptation, not native prompt-token attention.
- Position metadata is a confounder only and never a score weight.
- B1 cannot support/reject H2 or H3 formally.
- B2 sampling cannot change based on B1 effect values.
- Selection or anchors cannot access gold, predictions, metrics, invalidity, or Stage C0-A outcomes.
- No generation, GPU run, Slurm submission, or Stage C.1 work is part of this freeze.

Primary machine-readable authority: `outputs/stage_c0_b_protocol_freeze_20260811_021020/protocol.json`; expected schema, acceptance criteria, stop conditions, leakage audit, and resource estimate are beside it.

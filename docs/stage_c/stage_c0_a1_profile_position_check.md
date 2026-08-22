# Stage C.0-A.1 H2O Profile Position Check

Population: 250 formal-pilot PAG contexts, paired H2O/StreamingLLM at budgets 96/192/384. Primary summaries use the 706 context-budget pairs compressed during prefill, because prompt-end profile retention is unchanged for non-prefill-compressed pairs.

Profile position is the token-mass-weighted normalized position of `USER_PROFILE`. Bins are deterministic global rank tertiles over all 250 PAG contexts, with `(task, sample_id)` tie breaking: early 84, middle 83, late 83. No outcome informed the bins.

Overall H2O minus StreamingLLM profile layout coverage is `+0.1745` (95% context-bootstrap CI `[0.1652, 0.1835]`). Within position bins:

| Position bin | Paired context-budgets | Mean difference | 95% CI |
|---|---:|---:|---:|
| early | 252 | +0.2189 | [0.2014, 0.2365] |
| middle | 223 | +0.1857 | [0.1691, 0.2027] |
| late | 231 | +0.1153 | [0.1030, 0.1276] |

The advantage remains positive in all broad position strata, so position alone does not descriptively eliminate it. Its magnitude changes materially across strata and budget, including a near-zero late-position difference at budget 384 (`+0.0096`, CI `[-0.0101, 0.0280]`).

```text
H2O_PROFILE_POSITION_VERDICT = POSITION_PARTIALLY_EXPLAINS
```

This is descriptive adjustment, not causal identification. Position, profile length, prompt length, task, and budget remain interdependent. The result does not license the claim that H2O “preserves personalization better”; it only establishes a residual profile-layout difference inside coarse position strata.

Structured authority: `outputs/stage_c0_b_protocol_freeze_20260811_021020/tables/c0_a1_profile_position_adjusted_summary.{csv,json}`.

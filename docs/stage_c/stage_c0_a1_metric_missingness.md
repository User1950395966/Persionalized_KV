# Stage C.0-A.1 Null Metric Missingness

No metric value was imputed. The 21 sealed null `metric_contribution` records are `STRATUM_CONCENTRATED`.

All 21 occur in:

```text
task = LaMP-3
method = rag
policy = streamingllm_strict_candidate
compression_state = PREFILL_AND_DECODE_COMPRESSED
prediction_validity_status = parsed_but_invalid_prediction
strict-full agreement available = true (and false in all 21)
```

Budget distribution is 13 at 96, 5 at 192, and 3 at 384. The overall compressed-policy missing rate is 0.7%; it is 10.19% among the 206 parsed-invalid records and 100% for the three fully specified null strata.

The deterministic concentration rule was declared before interpretation: a level is concentrated when it contains at least five nulls and its missing rate is at least twice the overall rate. Task, method, policy, and invalid-status levels trigger it.

Consequences:

- strict-full prediction-agreement analyses retain these records because agreement is available;
- metric-preservation association for `LaMP-3 × rag × StreamingLLM`, especially budget 96, is selectively missing for invalid predictions;
- metric-based conclusions in that stratum must not be treated as representative of all compressed outputs;
- invalid-output counts and region-retention values themselves remain observed.

Structured authority: `outputs/stage_c0_b_protocol_freeze_20260811_021020/tables/c0_a1_null_metric_distribution.{csv,json}`.

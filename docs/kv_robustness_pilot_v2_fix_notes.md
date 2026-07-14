# KV Robustness Pilot v2 Repair Notes

## Scope

Job 4408 completed all 6 tasks x 5 prompt methods x 3 KV policies, but Slurm marked it failed because its final checker returned FAIL. The frozen v2 full_kv reference remains the anchor because it is the completed, checked 500-sample prompt-baseline condition for every task and method. Compression drops are meaningful only when prompts, sample IDs, model generation settings, and the full_kv anchor are aligned.

The original job 4408 completed all generations but failed the final checker. Its full_kv results are exactly aligned with the frozen v2 reference, and its streamingllm_approx results can be reused after checker fixes. However, the h2o_shared results from job 4408 are invalid because SDPA did not provide usable attention statistics.
The repaired pilot reruns h2o_shared with an eager attention backend and validates non-empty attention statistics before accepting H2O-style results.

This repair does not rerun the entire 90-combination matrix. It reuses the verified 4408 full_kv and streamingllm_approx artifacts, runs 30 eager full_kv calibration combinations, and reruns 30 eager h2o_shared combinations. The 4408 h2o_shared artifacts are retained as read-only evidence but are not merged as valid H2O-style results.

## Checker Fixes

The 4408 checker used Python truthiness on CSV values. In particular, bool("False") evaluates to True. The repaired checker uses explicit parsing for true, false, 1, 0, yes, no, empty values, nan, none, and null. This applies to needs_manual_inspection and the repair validation fields for debug_required, tail_retention_pass, has_attention_stats, and valid_attention_stats.

The old StreamingLLM DEBUG_REQUIRED rows were caused by a last-800-character prompt suffix heuristic. The repair prioritizes token-level retained indices and tail_retention_pass_rate. A row with valid sink/recent retention and tail_retention_pass_rate of 1.0 is not DEBUG_REQUIRED merely because the human-readable prompt suffix does not contain a complete instruction string. Missing token-level retention data is WARN rather than FAIL.

## H2O Attention Validity

The old h2o_shared run used SDPA. SDPA did not return usable output_attentions tensors, so heavy-hitter scores were zero and ties selected early tokens rather than attention-informed heavy hitters. Those results are invalid and must not be interpreted as H2O-style policy results.

The repaired h2o_shared path forces attn_implementation=eager. It requires output_attentions=True, non-empty attention layers, usable tensor shapes, nonzero score variation for non-trivial sequences, and a budget-compliant retained cache. It records attn_backend, has_attention_stats, num_attention_layers, attention_shape_summary, heavy_score_nonzero_rate, heavy_score_std, heavy_indices_count, recent_indices_count, and retained_kv_len for each sample.

Eager full_kv calibration is required because changing the attention backend is an implementation change. All 30 task x method full_kv eager outputs must reproduce the frozen v2 reference score within tolerance and match frozen predictions exactly. If calibration fails, h2o_shared is marked h2o_shared_eager_not_comparable_to_frozen_reference and its compression drops are not interpreted.

## Policy Labels

This pilot evaluates currently available approximate KV policies under the frozen v2 prompt baseline. It should not be reported as a strict reproduction of StreamingLLM or H2O.
streamingllm_approx is a StreamingLLM-style approximation based on attention sinks plus recent tokens under HuggingFace KV pruning. It does not implement pre-RoPE key caching or rolling positional re-indexing.
h2o_shared is an H2O-style shared heavy-hitter policy. It should be reported as an H2O-style shared policy unless a later strict implementation matches the original paper more closely.
A later strict reproduction stage should separately implement and validate strict StreamingLLM and strict H2O before paper-final experiments.

window_kv is intentionally excluded from this paper-facing repair pilot. The prompt methods are unchanged: no_profile, icl_recent, rag, majority_profile_pag, and proper_style_pag. majority_profile_pag remains the weak majority-prior baseline, and proper_style_pag remains rich generated profile plus top-1 BM25 retrieval.

## Drop Definitions

For Accuracy and ROUGE-L:

    compression_drop = frozen_full_kv_score - compressed_kv_score
    relative_drop = compression_drop / abs(frozen_full_kv_score)

For LaMP-3 MAE, lower is better:

    compression_drop = compressed_kv_mae - frozen_full_kv_mae
    relative_drop = compression_drop / abs(frozen_full_kv_mae)

A positive drop means compression hurts. A negative drop is marked needs_manual_inspection and is not reported as compression improving performance. Zero denominators leave relative_drop blank.

## Submission

Submit the repair with:

    sbatch scripts/submit_kv_robustness_pilot_v2_fix.sh

The script creates:

    outputs/kv_robustness_pilot_v2_fix_YYYYMMDDHHMM/

It writes the merged table, drop table, eager calibration report, H2O attention validation, checker repair report, StreamingLLM check repair report, and a run manifest. It does not overwrite:

    outputs/kv_robustness_pilot_v2_202607101740/

## Outputs And Review

Primary files in the repaired output directory are:

- kv_robustness_table.md and kv_robustness_table.csv
- compression_drop_table.md and compression_drop_table.csv
- policy_summary.md
- method_robustness_summary.md
- kv_reproducibility_check.md and kv_reproducibility_check.json
- eager_full_kv_calibration.md and eager_full_kv_calibration.json
- h2o_attention_validation.md and h2o_attention_validation.json
- streamingllm_check_fix_report.md
- checker_fix_report.md
- run_manifest.json

Inspect any negative compression_drop rows, partial/no-compression rows, WARN_MISSING_TOKEN_LEVEL_RETENTION_STATS rows, failed eager calibration rows, and failed H2O attention validation rows manually. A passing repaired pilot remains an approximate-policy robustness pilot, not a strict StreamingLLM or strict H2O result.

Project Snapshot: LaMP Personalized Prompt Baselines and KV Robustness

Date: 2026-07-14
Project path: /home/xiaopli2/rzh/model_lamp/
Previous snapshot date: 2026-07-07

0. Current Executive Summary

As of 2026-07-14, the project has completed and frozen the 6-task PROPER-style prompt-based full_kv baseline v2. This is now the valid reference table for later KV robustness / compression-drop experiments.

The main prompt baseline chain is now clean:

Local LaMP sample
→ data schema audit
→ task-specific prompt template
→ prompt-based personalization construction
   ├── no_profile
   ├── icl_recent
   ├── rag
   ├── majority_profile_pag
   └── proper_style_pag
→ Qwen2.5-7B-Instruct
→ full_kv generation
→ task-specific metric evaluation
→ frozen v2 full_kv prompt baseline table

The earlier pag ambiguity has been resolved. The old weak PAG implementation has been renamed / separated as majority_profile_pag, while the paper-aligned PAG approximation is now proper_style_pag, defined as:

LLM-generated rich user profile
+ top-1 BM25 retrieved user history
+ current task input/instruction

KV robustness pilot was attempted with full_kv / streamingllm_approx / h2o_shared. The pipeline and sample alignment worked, but the pilot cannot be frozen because h2o_shared is not valid under the current implementation. streamingllm_approx is usable only as an approximate sub-pilot, not as strict StreamingLLM.

Current next step: start strict KV baseline reproduction planning, based on the two local PDFs:

/home/xiaopli2/rzh/model_lamp/H2O_Heavy_Hitter_Oracle_Efficient_Generative_Inference.pdf
/home/xiaopli2/rzh/model_lamp/StreamingLLM_Attention_Sinks.pdf

The next Codex task should not run full LaMP experiments immediately. It should first read the PDFs, write a strict reproduction design document, identify implementation gaps, and only then implement small sanity tests.

⸻

1. Completed Since 2026-07-07

1.1 LaMP-1 History Formatting Safeguard

A LaMP-1 safeguard was implemented and passed.

Purpose: prevent ICL / RAG / PAG from fabricating historical citation decisions.

Important rule:

LaMP-1 history/profile may include:
- historical paper titles
- abstracts
- paper metadata
- research topics
- safe user research interests inferred from paper content
LaMP-1 history/profile must not include:
- "User selected citation: X"
- "User cited paper: X"
- "citation decision: X"
- historical gold label leakage

Result:

LaMP-1 safeguard: PASS
no_profile / icl_recent / rag / pag: PASS
fake citation decision history: not found
gold label appears only as current candidate: allowed

⸻

1.2 100-sample full_kv sanity

A 100-sample full_kv sanity run was completed.

Experiment matrix:

LaMP-1/2/3/4/5/7
×
no_profile / icl_recent / rag / pag
×
full_kv

Result:

reproducibility check: PASS
leakage check: PASS
template check: PASS
metric check: PASS
profile cache: non-empty
debug prompts: complete

This confirmed that the initial prompt-baseline pipeline, metrics, prompt templates, profile cache, and debug outputs worked.

⸻

1.3 500-sample full_kv main v1

A 500-sample larger main run was completed.

Output directory:

/home/xiaopli2/rzh/model_lamp/outputs/proper_prompt_baselines_fullkv_main_202607081036/

The run completed successfully, but later audit showed the old pag implementation was not faithful to the intended PROPER/Tan-style PAG. It was closer to a majority-label profile prior.

v1 was useful for pipeline validation, but it should not be the final prompt-baseline reference table.

⸻

1.4 PAG Implementation / Paper-Alignment Audit

A PAG audit was performed after discovering that LaMP-2 PAG profiles were very weak.

Audit finding:

old pag = User Profile + truncated/all User History + User Instruction

For LaMP-2, the profile was usually:

most popular category: X

Audit statistics for LaMP-2:

profiles checked: 30 / 500
avg profile tokens: 4.13
duplicate ratio: 0.398
majority-label-only ratio: 1.0
topic preference ratio: 0.0
label distribution ratio: 0.0
confusable category ratio: 0.0
constant template: false, but same template shape

Prompt audit:

profile section order: User Profile -> User History -> User Instruction
contains user history: 1.0
avg profile tokens: 4.00
avg history tokens: 612.10
history/profile token ratio: 153.03
explicit profile-use instruction rate: 0.0
hard prior risk rate: 1.0
gold leakage count: 0

Error analysis:

PAG prediction == user majority label: 0.6340
gold == user majority label: 0.6520
PAG accuracy when gold == majority: 0.8374
PAG accuracy when gold != majority: 0.4770
RAG correct when PAG wrong: 0.3056
PAG correct when RAG wrong: 0.2126

Audit conclusion:

paper_alignment: partial / uncertain
old pag is better described as majority_profile_pag or weak_profile_pag

Decision: do not merely rename in README; implement a stronger paper-aligned PAG variant.

⸻

1.5 PAG v2 Implementation Fix

PAG v2 was implemented.

Old pag was explicitly separated as:

majority_profile_pag

Definition:

A weak majority-prior profile baseline derived from user history.
For LaMP-2, it is usually a majority-label prior.
This should not be described as faithful prior-work PAG.

New method:

proper_style_pag

Definition:

LLM-generated rich user profile
+ top-1 BM25 retrieved user history
+ current task input/instruction

Profile generator:

/home/xiaopli2/models/Qwen2.5-7B-Instruct
temperature = 0

LaMP-2 sanity run:

Slurm job: 4381
status: COMPLETED
exit: 0:0
output: /home/xiaopli2/rzh/model_lamp/outputs/proper_style_pag_lamp2_sanity_202607091453/

LaMP-2 sanity results:

Method                Accuracy   Macro-F1   Avg Profile Tokens   Avg Retrieved Items
no_profile            0.5900     0.3313     0.00                 0.00
rag                   0.7600     0.4348     0.00                 4.99
majority_profile_pag  0.7800     0.5096     5.02                 0.00
proper_style_pag      0.7600     0.4597     382.70               1.00

Checks passed:

reproducibility_check: PASS
pag_v2_alignment_check: PASS
lamp2_profile_quality_check: PASS
leakage check: PASS

⸻

1.6 6-task full_kv main v2

After PAG v2, a new 6-task full_kv main v2 was run and frozen.

Slurm job:

job_id = 4405
status = COMPLETED
exit code = 0:0
elapsed = 03:07:42

Output directory:

/home/xiaopli2/rzh/model_lamp/outputs/proper_prompt_baselines_fullkv_main_v2_202607101101

Validated status:

6 tasks × 5 methods = 30/30 completed
500 predictions and 500 stats per task-method
all rows are full_kv
no window_kv / streamingllm_approx / h2o_shared in this run
no_profile has 0 profile/history/retrieval tokens
rag has no generated profile
proper_style_pag uses rich profile + exactly top-1 retrieved history
LaMP-1 fake citation-decision count = 0
LaMP-2 remains article/news classification
LaMP-3 gain uses no_profile_mae - current_mae
LaMP-7 remains tweet paraphrasing
profile cache is non-empty: 500 profiles per task for both profile methods
profile_quality, reproducibility, and pag_v2_alignment: PASS

Frozen v2 main scores:

Task              no_profile   ICL      RAG      majority_profile_pag   proper_style_pag
LaMP-1 Acc ↑      0.4440       0.2160   0.5100   0.3500                 0.5440
LaMP-2 Acc ↑      0.5720       0.6660   0.7460   0.7340                 0.7560
LaMP-3 MAE ↓      0.4640       0.4320   0.2560   0.2980                 0.2960
LaMP-4 R-L ↑      0.1119       0.1174   0.1182   0.1211                 0.1092
LaMP-5 R-L ↑      0.3672      0.3874   0.4000   0.4042                 0.4279
LaMP-7 R-L ↑      0.3910       0.4011   0.4024   0.4098                 0.3743

Important interpretation:

This v2 full_kv table is the valid reference condition for later KV robustness / compression-drop analysis.

⸻

2. KV Robustness Pilot Attempts

2.1 KV pilot v2 job 4408

A KV robustness pilot was attempted using:

LaMP-1/2/3/4/5/7
×
no_profile / icl_recent / rag / majority_profile_pag / proper_style_pag
×
full_kv / streamingllm_approx / h2o_shared
×
same 500 samples as frozen v2

Slurm job:

job_id = 4408
status = FAILED (1:0)

Important: job failure was due to final checker failure, not generation interruption.

Output directory:

/home/xiaopli2/rzh/model_lamp/outputs/kv_robustness_pilot_v2_202607101740

What worked:

90/90 combinations generated
500 samples per combination
sample manifest passed
prompt hash passed
profile cache passed
LaMP semantics passed
leakage check passed
30/30 full_kv scores exactly matched frozen v2
full_kv delta = 0.0 for all rows
full_kv per-sample prediction match rate = 1.0 for all rows

Problems:

1. checker false positives due to CSV bool parsing:
   string "False" was treated as Python truthy.
2. streamingllm_approx DEBUG_REQUIRED false positives:
   old tail-window check used last 800 characters.
   actual tail_retention_pass_rate = 1.0.
3. h2o_shared invalid:
   SDPA backend does not support output_attentions=True.
   h2o_shared did not receive usable attention statistics.
   heavy-hitter selection degenerated into zero-score tie behavior.

Conclusion:

full_kv results valid
streamingllm_approx likely reusable after checker fixes
h2o_shared invalid
pilot cannot be frozen

⸻

2.2 Repaired KV pilot job 4473

A repair job was attempted.

Slurm job:

job_id = 4473
status = COMPLETED_WITH_CHECK_FAILURES

Output directory:

/home/xiaopli2/rzh/model_lamp/outputs/kv_robustness_pilot_v2_fix_202607131642

Fixes that worked:

CSV bool parsing fixed
streamingllm_approx tail/sink/recent token checks passed
old DEBUG_REQUIRED false positives removed
old full_kv / streaming reuse, sample alignment, prompt semantics, leakage checks passed

H2O still blocked:

eager full_kv calibration 30/30 failed to align with frozen v2 reference.
Even when aggregate scores matched, per-sample predictions diverged.
Example: LaMP-4 ICL ROUGE-L remained 0.1174, but prediction match rate was only 0.166.

OOM problem:

LaMP-3 h2o_shared for icl_recent / rag / majority_profile_pag / proper_style_pag OOM
failures occurred around sample 132
example ICL prompt length: 5512 tokens
eager output_attentions=True required full attention matrix
extra allocation about 2.71–5.07 GiB

Attention validation:

For completed 26/30 H2O combinations:
backend = eager
28 attention layers
non-empty and non-zero attention score statistics

But because eager full_kv calibration did not align with frozen SDPA reference, these H2O results cannot be used for frozen-v2 anchored compression drop.

Conclusion:

h2o_shared cannot be reported as valid H2O result
streamingllm_approx can be kept only as approximate sub-pilot
current KV pilot cannot be frozen

⸻

3. Current Method Status

3.1 Valid and Frozen

full_kv v2 prompt baseline reference

Status:

valid
frozen
paper-usable as prompt baseline reference

Output:

/home/xiaopli2/rzh/model_lamp/outputs/proper_prompt_baselines_fullkv_main_v2_202607101101

⸻

3.2 Valid but Approximate Only

streamingllm_approx

Status:

usable only as approximate sub-pilot
not strict StreamingLLM

Important note:

streamingllm_approx uses attention sink + recent-token style pruning under the current implementation.
It must not be described as strict StreamingLLM unless a later implementation passes strict paper reproduction checks.

Observed effects in pilot:

Many zero-drop rows occurred because prompts did not trigger compression.
Non-zero compressed rows showed large degradation in several personalized prompts.
Examples:
LaMP-1 ICL: 0.216 -> 0.052
LaMP-1 RAG: 0.510 -> 0.088
LaMP-1 majority_profile_pag: 0.350 -> 0.000
LaMP-5 ICL: 0.3874 -> 0.1302
LaMP-5 RAG: 0.4000 -> 0.1091
LaMP-5 majority_profile_pag: 0.4042 -> 0.1047
LaMP-3 ICL had negative MAE drop -0.0072 and was marked needs_manual_inspection.

⸻

3.3 Invalid for Paper-facing H2O

h2o_shared

Status:

invalid for frozen-v2 anchored H2O drop
not paper-usable

Reasons:

1. Under SDPA, output_attentions=True is unsupported / unavailable.
2. Without attention statistics, heavy-hitter scoring degenerates.
3. Under eager backend, H2O can obtain attention statistics, but eager full_kv is not prediction-aligned with frozen SDPA reference.
4. Eager attention causes OOM for long LaMP-3 prompts.
5. Current h2o_shared should not be reported as strict H2O or valid H2O-style result.

⸻

4. Important Experimental Invariants

These must not regress in future work.

4.1 Task Semantics

LaMP-1:

Citation identification.
No fabricated historical citation decision.
No historical gold label leakage.

LaMP-2:

Local Article/News Category Classification.
Do not revert to movie tagging.

LaMP-3:

Main metric = MAE ↓.
personalization_gain = no_profile_mae - current_mae.
For KV compression:
compression_drop = compressed_mae - full_kv_mae.

LaMP-7:

Tweet paraphrasing.
Do not revert to next-tweet generation.

⸻

4.2 Prompt Methods

Current prompt methods:

no_profile
icl_recent
rag
majority_profile_pag
proper_style_pag

Definitions:

no_profile:
  no user history, no profile, no retrieval
icl_recent:
  recent user history as in-context examples
rag:
  query-relevant retrieved user history, no generated profile
majority_profile_pag:
  weak majority-prior profile baseline
  retained as an ablation
  not faithful prior-work PAG
proper_style_pag:
  rich LLM-generated user profile
  + top-1 BM25 retrieved history
  + current task input
  approximates PROPER/Tan-style PAG

Do not collapse majority_profile_pag and proper_style_pag back into a single pag.

⸻

4.3 KV Compression Drop

For higher-is-better metrics such as Accuracy / ROUGE-L:

compression_drop = full_kv_score - compressed_kv_score

For LaMP-3 MAE, lower-is-better:

compression_drop = compressed_kv_mae - full_kv_mae

Interpretation:

drop > 0  compression hurts
drop ≈ 0  robust
drop < 0  compressed result appears better; requires manual inspection

⸻

5. Current Research Direction Decision

After the failed H2O pilots, the project should not continue patching h2o_shared.

Recommended transition:

Stop patching approximate h2o_shared.
Start strict KV baseline reproduction stage.

Rationale:

The current prompt baseline is clean and frozen.
The approximate KV pipeline revealed important backend and attention-statistics issues.
For paper credibility, strict StreamingLLM / strict H2O reproduction should now be planned and implemented based on the original papers.

⸻

6. Local Papers for Strict Reproduction

Two papers are already in the workspace:

/home/xiaopli2/rzh/model_lamp/H2O_Heavy_Hitter_Oracle_Efficient_Generative_Inference.pdf
/home/xiaopli2/rzh/model_lamp/StreamingLLM_Attention_Sinks.pdf

The next Codex session should read these PDFs before implementation. It should not rely only on memory or the old approximate code.

⸻

7. Recommended Next Step

The next step should be:

Strict KV baseline reproduction planning + minimal implementation sanity

Not:

full LaMP KV run
full dev run
another repaired h2o_shared rerun
freezing current KV pilot

The first Codex task in the new session should ask for:

1. Read the local StreamingLLM and H2O PDFs.
2. Write strict_kv_baseline_reproduction_plan.md.
3. Identify gaps between old approximate implementations and strict paper algorithms.
4. Propose backend-comparable and memory-safe implementations.
5. Implement only minimal strict candidates if feasible.
6. Run only toy / 10-sample sanity through Slurm if needed.
7. Do not run full LaMP.

⸻

8. Suggested Prompt for Next Codex Session

Use the following task framing:

请在 /home/xiaopli2/rzh/model_lamp/ 当前代码基础上，启动 strict KV baseline reproduction planning 阶段。
当前 frozen full_kv v2 reference 已完成：
/home/xiaopli2/rzh/model_lamp/outputs/proper_prompt_baselines_fullkv_main_v2_202607101101
旧 approximate KV pilot 结论：
- full_kv 与 frozen v2 完全对齐；
- streamingllm_approx 可作为 approximate sub-pilot，但不是 strict StreamingLLM；
- h2o_shared 无法作为有效 H2O 结果：SDPA 下 attention stats 不可用，eager backend 与 frozen reference 不对齐且 LaMP-3 OOM。
两篇论文已放在：
/home/xiaopli2/rzh/model_lamp/H2O_Heavy_Hitter_Oracle_Efficient_Generative_Inference.pdf
/home/xiaopli2/rzh/model_lamp/StreamingLLM_Attention_Sinks.pdf
本轮任务：
1. 先阅读两篇 PDF；
2. 新增 docs/strict_kv_baseline_reproduction_plan.md；
3. 梳理 strict StreamingLLM 与 strict H2O 的算法要求；
4. 对比当前 streamingllm_approx / h2o_shared 的差距；
5. 设计 backend-comparable、memory-safe 的 strict reproduction 方案；
6. 如可行，新增 strict_streamingllm / strict_h2o candidate，但不要覆盖旧实现；
7. 只做 toy 或 max_samples=10 的 sanity；
8. 不要运行完整 LaMP；
9. 不要持续监视 Slurm job；如果提交 job，只报告 job id 和预期输出目录，结果由我回传。

⸻

9. Slurm Interaction Rule

For future Codex work:

Use Slurm submission scripts.
Do not continuously monitor jobs.
Do not loop squeue.
Submit the job, report job id and expected output directory, then stop.
The user will report success/failure.

This rule is important because long Slurm jobs waste Codex context and token budget.

⸻

10. Final Current Status

As of 2026-07-14:

Prompt baseline stage:
  completed and frozen
PAG v2:
  completed and frozen
Full_kv reference:
  completed and frozen
Approximate streamingllm pilot:
  usable only as approximate sub-pilot
h2o_shared:
  invalid for paper-facing results
Next:
  strict StreamingLLM / strict H2O reproduction planning based on local PDFs

One-line summary:

We now have a clean frozen full_kv personalized prompt baseline, but the approximate KV methods are not sufficient for paper-final claims; the next stage is strict KV baseline reproduction design before any full-scale KV experiment.
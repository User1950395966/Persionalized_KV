Project Snapshot: LaMP Personalized Prompt Baselines and Strict KV Robustness

更新时间：2026-07-21
项目路径：/home/xiaopli2/rzh/model_lamp/
上一版 snapshot：2026-07-14
本文用途：供新 GPT 对话窗口快速恢复项目上下文、实验进度与后续决策，不是直接给 Codex 执行的 Prompt。

⸻

0. 当前执行摘要

截至 2026-07-21，项目已经完成以下主要阶段：

1. 冻结 6-task PROPER-style prompt-based full_kv baseline v2；
2. 判定旧 streamingllm_approx 与 h2o_shared 不能作为严格论文复现；
3. 实现 StreamingLLM 与 H2O 的 strict candidate；
4. 建立独立 tokenwise strict generation backend；
5. 完成 Qwen2.5 模型级 KV/cache integration；
6. 完成 strict full backend calibration；
7. 完成 H2O decode side-channel 数值验证；
8. 完成 StreamingLLM 长上下文稳定性验证；
9. 完成 10-sample LaMP Stage C sanity；
10. 完成 strict reproduction audit 与 invalid-output root-cause diagnosis；
11. 发现并修复 H2O 的 prefill 算法错误；
12. 完成 paper-style H2O prefill 显式 reference 验证；
13. 完成原 12-context、4-budget、108-run targeted revalidation；
14. 当前已经达到：
    READY_FOR_METHOD_SPECIFIC_PILOT。

当前建议的下一阶段是：

50-sample Method-Specific KV Budget Pilot

建议实验范围：

* 任务：
    * LaMP-1
    * LaMP-2
    * LaMP-3
    * LaMP-5
    * LaMP-7
* Prompt methods：
    * rag
    * proper_style_pag
* Policies：
    * full_kv_strict_backend
    * streamingllm_strict_candidate
    * h2o_strict_candidate
* Budgets：
    * 96
    * 192
    * 384
* 每任务 50 个固定样本；
* 预计 500 个 prompt contexts；
* 预计 3500 个 core model runs。

该 pilot 的 Prompt 已经设计完成，但截至本 snapshot，尚未收到正式 pilot 的 Slurm job 结果。

正式 aliases 仍保持锁定：

* strict_streamingllm
* strict_h2o

当前仍不应设置：

STRICT_REPRODUCTION_READY=true

⸻

1. 总体研究目标

本项目围绕 LaMP personalized LLM tasks，研究两个层面：

1.1 Prompt-based personalization

复现和比较：

* no_profile
* ICL
* RAG
* profile-based generation
* PROPER-style profile-augmented prompting

目标是形成可控、可解释、任务语义正确的 Personalized AI prompt baseline。

1.2 Personalized prompt 下的 KV-cache robustness

在冻结 prompt context 的前提下，研究：

* full KV cache；
* StreamingLLM-style compression；
* H2O-style heavy-hitter compression；

对个性化长上下文的影响。

核心研究问题是：

Personalized prompts 包含用户画像、历史和当前任务指令。当 KV budget 受限时，通用 KV compression 方法能否保留个性化信息和任务约束？不同 prompt organization 对 KV compression robustness 有什么影响？

⸻

2. 冻结的完整实验链路

2.1 Prompt baseline 链路

Local LaMP sample
→ task/schema audit
→ task-specific prompt template
→ prompt-based personalization
   ├── no_profile
   ├── icl_recent
   ├── rag
   ├── majority_profile_pag
   └── proper_style_pag
→ Qwen2.5-7B-Instruct
→ original SDPA full_kv
→ task-specific parser
→ task-specific metric
→ frozen full_kv v2 prompt baseline table

2.2 Strict KV 链路

Frozen LaMP sample and prompt
→ tokenwise strict generation backend
   ├── full_kv_strict_backend
   ├── streamingllm_strict_candidate
   └── h2o_strict_candidate
→ same-backend generation
→ per-sample prediction and KV diagnostics
→ compression delta relative to strict full
→ budget sensitivity and robustness analysis

⸻

3. 冻结的 Prompt Baseline v2

输出目录：

/home/xiaopli2/rzh/model_lamp/outputs/proper_prompt_baselines_fullkv_main_v2_202607101101/

历史 Slurm job：

4405

状态：

* COMPLETED
* exit 0:0

实验矩阵：

LaMP-1/2/3/4/5/7
×
no_profile / icl_recent / rag / majority_profile_pag / proper_style_pag
×
full_kv
×
500 samples

30/30 task-method combinations 成功完成。

冻结分数：

Task	no_profile	ICL	RAG	majority_profile_pag	proper_style_pag
LaMP-1 Accuracy ↑	0.4440	0.2160	0.5100	0.3500	0.5440
LaMP-2 Accuracy ↑	0.5720	0.6660	0.7460	0.7340	0.7560
LaMP-3 MAE ↓	0.4640	0.4320	0.2560	0.2980	0.2960
LaMP-4 ROUGE-L ↑	0.1119	0.1174	0.1182	0.1211	0.1092
LaMP-5 ROUGE-L ↑	0.3672	0.3874	0.4000	0.4042	0.4279
LaMP-7 ROUGE-L ↑	0.3910	0.4011	0.4024	0.4098	0.3743

该表是：

* prompt-method baseline；
* frozen SDPA anchor；
* frozen sample/task reference。

它不是 strict KV compression 的直接 reference。

⸻

4. 冻结的任务语义

后续任何实验都不能回退或篡改以下定义。

4.1 LaMP-1

任务：

citation identification

当前 query 中包含 citation candidates，模型只能输出当前 candidate label。

历史用户信息允许包含：

* 历史论文标题；
* 摘要；
* 元数据；
* 研究主题；
* 基于论文内容安全推断的研究兴趣。

禁止历史中出现伪造 citation decision：

* User selected citation: X
* User cited paper: X
* citation decision: X

禁止历史 gold label 泄漏。

4.2 LaMP-2

本地任务为：

Local Article/News Category Classification

不是：

* movie tagging；
* movie genre；
* LaMP-2M movie task。

当前 label space 为 sample-local article/news categories。

模型输出不属于当前合法 label space 时：

* 保留原始输出；
* 标记 invalid；
* 不映射到相似合法标签；
* 不伪装为 parser crash。

4.3 LaMP-3

任务为 rating prediction。

主指标：

MAE ↓

Prompt personalization gain：

personalization_gain
= no_profile_mae - current_mae

Strict KV compression delta：

compression_delta
= strict_full_mae - compressed_mae

统一解释：

* positive：compressed 优于 strict full；
* zero：无变化；
* negative：compression 造成退化。

非法 rating 不得 clamp 到 1–5。

如果当前组合没有合法 metric records，MAE 与 compression delta 应为 null。

4.4 LaMP-7

任务：

tweet paraphrasing

不得回退成：

next-tweet generation

⸻

5. Prompt Methods 定义

5.1 no_profile

* 无用户历史；
* 无用户画像；
* 无 retrieval；
* 仅当前输入和任务指令。

5.2 icl_recent

使用最近用户历史作为 in-context examples。

5.3 rag

使用 query-relevant retrieved user history。

不生成用户画像。

5.4 majority_profile_pag

旧弱 PAG baseline。

特点：

* 轻量 profile prior；
* LaMP-2 中通常接近 majority-label prior。

推荐描述：

majority_profile_pag is a lightweight profile-prior baseline retained as a weak profile-based ablation.

不得称为 faithful PROPER-style PAG。

5.5 proper_style_pag

定义：

rich LLM-generated user profile
+ top-1 BM25 retrieved history
+ current task input/instruction

Profile generator：

/home/xiaopli2/models/Qwen2.5-7B-Instruct

配置：

temperature = 0

只使用 top-1 retrieval，不拼接全部截断历史。

它是对 PROPER Appendix A.2 / Tan-style PAG 的本地近似。

已记录的差异：

原工作相关实现曾使用 Vicuna-7B，本项目使用本地 Qwen2.5-7B-Instruct。

⸻

6. 旧 Approximate KV Baselines 的最终定位

6.1 streamingllm_approx

旧实现：

* attention sink；
* recent window；
* Hugging Face KV gather/pruning。

它不是严格 StreamingLLM。

只能作为 historical approximate sub-pilot，不应进入当前 strict 结果。

6.2 h2o_shared

旧实现问题：

* 共享 keep indices；
* SDPA 下拿不到可靠 attention；
* eager backend 与 frozen SDPA reference 不对齐；
* 长 prompt 下完整 attention matrix 导致 OOM；
* 曾退化为 zero-score tie selection。

该方法已经判定：

* invalid；
* 不继续修补；
* 不进入 paper-facing strict H2O。

6.3 window_kv

用户当前不希望将其纳入论文主叙事。

除非研究方向明确改变，否则后续主实验不加入 window_kv。

⸻

7. Strict KV Candidate 初始阶段

2026-07-14 后，项目进入 strict KV reproduction。

阅读本地论文：

* StreamingLLM_Attention_Sinks.pdf
* H2O_Heavy_Hitter_Oracle_Efficient_Generative_Inference.pdf

新增核心设计文档：

* docs/strict_kv_baseline_reproduction_plan.md
* docs/strict_streamingllm_notes.md
* docs/strict_h2o_notes.md

新增 candidates：

* src/kv/strict_streamingllm.py
* src/kv/strict_h2o.py

初期 candidate 状态：

streamingllm_strict_candidate

最初实现：

* sink/recent retention；
* cache-relative position plan；
* fail-loud guards。

h2o_strict_candidate

最初实现：

* layer-wise score；
* KV-head-wise score；
* independent heavy/recent selection；
* per-head KV gather；
* single eviction per step。

初期 CPU synthetic tests：

12/12 PASS

但状态仍为：

NOT_READY

因为当时尚缺：

* Qwen attention/cache integration；
* pre-RoPE / rolling RoPE；
* GQA score collector；
* model-level cache plumbing；
* same-backend calibration。

⸻

8. Qwen Strict Backend 与 Micro Sanity

随后建立独立 tokenwise strict backend，使以下三种方法共享同一 generation path：

* full_kv_strict_backend
* streamingllm_strict_candidate
* h2o_strict_candidate

Micro sanity 输出：

outputs/strict_kv_qwen_micro_202607141820/

结果：

* Slurm：COMPLETED
* exit：0:0
* Micro sanity：PASS
* readiness：READY_FOR_10SAMPLE_LAMP_SANITY

8.1 Calibration

Original SDPA full_kv 与 strict full：

Prompt	Tokens	Status	Max logit error	Mean error	Token match
Short	41	TOKEN_EXACT	0.3750	0.0344	100%
Boundary	51	TOKEN_EXACT	1.7500	0.0596	100%
Long	70	TOKEN_EXACT	0.4375	0.0566	100%

Strict full 重复运行：

* LOGIT_ALLCLOSE
* max error = 0

结论：

* strict backend deterministic；
* 与 frozen original SDPA token-exact；
* 但不是 logit-equivalent。

因此，必须拆分：

backend_delta
= strict_full - frozen_sdpa_full

和：

compression_delta
= compressed_policy - strict_full

对 lower-is-better metric 使用反向定义，以保持 positive 表示改善。

8.2 StreamingLLM micro

* sink retention = 1.0；
* recent retention = 1.0；
* final cache = 48；
* position/budget checks 全部通过。

8.3 H2O micro

* score 非空；
* score finite；
* score nonzero；
* score 有方差；
* layer/head selections 独立；
* 未退化为 StreamingLLM 或 zero-score tie。

性能仅适合作为 correctness backend：

* StreamingLLM 约慢 2 倍；
* H2O 约慢 3–4 倍；
* 不能宣称吞吐提升；
* 只能先讨论 KV footprint reduction。

⸻

9. 10-sample LaMP Stage A/B/C

9.1 Stage A dry-run

Slurm job：

4519

结果：

* COMPLETED
* exit 0:0
* DRY_RUN_PASS

覆盖：

* 6 个任务；
* 3 个 prompt methods；
* 每任务 10 个 locked samples；
* 180 个 prompt contexts；
* failed_items = 0。

Stage A 不加载完整模型。

9.2 Stage B smoke

Slurm job：

4542

结果：

* COMPLETED 0:0
* SMOKE_PASS

测试：

* LaMP-2；
* rag；
* 第一个 locked sample；
* 三种 strict policies。

发现一条 H2O invalid category。

Checker 修复为区分：

* parser failure；
* parsed but invalid prediction；
* valid but incorrect prediction。

非法标签：

* 保持 invalid；
* metric = 0；
* 不映射为合法标签；
* 不误报 parser crash。

9.3 H2O decode side-channel validation

Slurm job：

4545

结果：

* COMPLETED 0:0
* SCORE_ALLCLOSE

指标：

* max score error = 0；
* mean score error = 0；
* Pearson ≈ 0.99999958；
* Spearman ≈ 0.99999988；
* top-k overlap = 1.0；
* Jaccard = 1.0；
* eviction indices exact match = 1.0。

GQA adaptation：

同一个 KV head 对应的 query heads 的 softmax attention probabilities 取 mean。

9.4 StreamingLLM long-context validation

Slurm job：

4546

结果：

* COMPLETED 0:0
* STREAMING_LONG_PASS

配置：

* prompt tokens = 388；
* generated tokens = 128；
* budget = 48；
* sink = 4；
* recent = 44；
* eviction steps = 467。

结果：

* sink retention = 1；
* recent retention = 1；
* cache 始终不超过 budget；
* position checks 全部通过；
* generation memory growth = 0 MB。

9.5 Stage C 10-sample sanity

输出：

outputs/strict_kv_lamp_10sample_stage_c_202607161142/

结果：

* 18/18 task-method shards PASS；
* 540 records；
* 180 locked contexts；
* 3 policies；
* 无 generation failure；
* 无 OOM；
* 无 NaN/Inf；
* 无 cache/position exception；
* 无 fallback；
* strict reference 始终为 full_kv_strict_backend。

最终状态：

READY_FOR_STRICT_REPRODUCTION_AUDIT

但：

STRICT_REPRODUCTION_READY=false

⸻

10. Stage C 暴露的问题

Stage C 出现：

116 parsed_but_invalid_prediction

其中：

* 115 来自 compressed candidates；
* 1 来自 strict full 的 LaMP-1/no_profile。

主要问题：

LaMP-1 / LaMP-2

压缩方法普遍明显低于 strict full，且出现大量非法 candidate labels。

LaMP-3

大量输出不在 1–5 rating space。

特别是：

LaMP-3 / proper_style_pag / streamingllm_strict_candidate

出现：

10/10 invalid

因此 MAE 和 compression delta 正确记录为 null。

LaMP-4

出现过一个 StreamingLLM 小幅正 delta：

约 +0.0254

但仅 10 samples，不能解释为性能提升。

LaMP-5 / LaMP-7

Stage C 中 compressed results 均低于 strict full。

该结果证明 pipeline 可运行，但不能直接说明 strict methods 在 LaMP 上最终效果差，因为当时 budget 48 极端，且 H2O prefill 仍存在算法问题。

⸻

11. Strict Reproduction Audit 与 Invalid-Output Diagnosis

Slurm job：

4598

状态：

* COMPLETED
* exit 0:0
* runtime：1:52:18

Diagnosis 输出：

outputs/strict_kv_invalid_output_diagnosis_202607161817/

Audit JSON：

outputs/strict_kv_reproduction_audit_202607161817/audit.json

Audit Markdown：

docs/strict_kv_reproduction_audit.md

11.1 Audit verdict

StreamingLLM

Verdict：

STRICT_ALGORITHMIC_REPRODUCTION_WITH_QWEN_ADAPTATION

Paper-facing name：

StreamingLLM reproduction adapted to Qwen2.5 RoPE/GQA using a correctness backend

Unlock：

No

H2O

当时 verdict：

CORRECTNESS_CANDIDATE

Paper-facing name：

online-tokenwise H2O correctness candidate with Qwen GQA adaptation

Unlock：

No

主要 blocker：

当前 H2O 在 prompt ingestion 过程中在线 eviction，而论文语义应先完成 prompt attention accumulation，再执行 initial heavy/recent selection。

11.2 Invalid-output diagnosis

116 invalid outputs，0 parser failures，34 null metric records。

主要 invalid 分布：

LaMP-1

* no_profile：full/H2O/Streaming = 1/1/9
* PAG：0/10/10
* RAG：0/10/9

LaMP-2

* no_profile：0/1/5
* PAG：0/9/9
* RAG：0/6/2

LaMP-3

* no_profile：0/1/7
* PAG：0/1/10
* RAG：0/8/7

LaMP-4/5/7 无 invalid outputs。

初步分类：

* 67 MULTIFACTOR / prefill-dominated；
* 1 STRICT_FULL_INVALID；
* 47 unresolved。

11.3 Region-loss 结论

Budget 48 下，180 contexts 的 physical retention ratio：

* ≤5%：24
* 5–10%：43
* 10–20%：55
* 20–40%：32
* 40%：26

关键区域 full-loss：

* system instruction：100%
* candidate labels：100%
* rating range：100%
* current query：
    * StreamingLLM 77.8%
    * H2O 100%

11.4 Diagnostic experiments

19 selected invalid cases：

* 17 在 instruction oracle 下恢复合法；
* 17 在 decode-only compression 下恢复合法；
* 0 在 prefill-only compression 下恢复合法。

说明非法输出主要由 prefill 期间任务信息损失造成。

11.5 Budget sensitivity

24 selected policy-sample outputs per budget：

Budget	Invalid rate
48	19/24 = 79.2%
96	8/24 = 33.3%
192	6/24 = 25.0%
384	3/24 = 12.5%

Instruction oracle 在 budget 48 下将 invalid 降为：

2/24

结论：

* budget 48 是 extreme stress setting；
* prefill information loss 是主要原因；
* 不应直接跑全量；
* 必须先修复 H2O prefill。

⸻

12. H2O Paper-Style Prefill 修复

旧 H2O 行为：

prompt token arrives
→ accumulate current score
→ cache over budget
→ immediate online eviction
→ ingest next prompt token

该行为导致：

* 早到 token 被过早删除；
* later prompt query 无法为已删除 token 提供 attention contribution；
* initial heavy hitters 形成过程不符合论文语义；
* task instruction、query、candidate labels 可能在完整 prompt scoring 前丢失。

修复后的行为：

complete prompt score accumulation
→ obtain per-layer/per-KV-head prompt scores
→ perform one initial heavy/recent selection
→ gather K/V/score/positions
→ enter decode
→ recurrent H2O eviction

新 mode：

prefill_mode = paper_style_full_prompt

旧 online mode 只能保留为 legacy comparison，不得进入正式结果。

⸻

13. H2O Prefill Reference Validation

Slurm job：

4663

输出：

outputs/h2o_paper_prefill_validation_20260720122553/paper_prefill_validation.json

结果：

* Slurm：COMPLETED
* exit：0:0
* runtime：29 秒
* readiness：H2O_PREFILL_VALIDATED

测试 cases：

Case	Prompt tokens	Initial pruning	Max error	Max tolerance ratio
short	32	0	7.21e-06	0.365
boundary	49	1	1.53e-05	0.369
medium	96	1	2.29e-05	0.375
long	192	1	7.63e-05	0.488

关键结果：

* 2240/2240 score comparisons 在逐元素 atol=1e-5, rtol=1e-5 内；
* max tolerance ratio = 0.4879 < 1；
* top-k overlap = 1.0；
* 448/448 initial keep selections exact match；
* 4 个 chunk sizes 的 initial indices 全部一致；
* decode score max error = 0；
* decode eviction indices 1344/1344 exact match；
* 32-token case 无 prefill/decode eviction；
* 独立 42-token identity check 与 strict full token/logit 完全一致；
* 无 NaN、Inf、fallback、OOM；
* frozen Stage C hash 未变；
* parser/metric/manifest 未变。

科学结论：

在以下范围内：

* Qwen2.5-7B；
* 28 layers；
* 4 KV heads；
* GQA mean aggregation；
* 32–192 tokens；

paper-style H2O prefill score、initial heavy/recent selection 和 decode continuation 与显式 reference 一致。

但仍不是 PAPER_EXACT，因为：

* GQA mean 是 Qwen adaptation；
* batch size = 1；
* 不支持 beam；
* runtime no-padding limitation；
* tokenwise correctness backend 未优化。

⸻

14. 12-Context Targeted Revalidation

Slurm job：

4666

输出：

outputs/h2o_paper_prefill_targeted_revalidation_20260720151403/

关键文件：

* targeted_revalidation.json
* h2o_before_after_summary.csv

状态：

* COMPLETED
* exit 0:0
* runtime：3:00:15

记录：

* strict-full controls：12/12
* H2O：48/48
* StreamingLLM：48/48
* diagnostic traces：108/108
* fallback/NaN/Inf/OOM/traceback：0

14.1 H2O 修复前后 invalid 对比

Budget	旧 H2O invalid	新 H2O invalid	新 H2O 与 strict full token-exact
48	10/12	2/12	10/12
96	4/12	0/12	11/12
192	3/12	0/12	12/12
384	1/12	0/12	12/12

剩余差异：

* budget 48：
    * 两个 LaMP-1/rag 输出 [None]
    * 仍为 invalid
* budget 96：
    * 唯一非 token-exact case 输出合法 [2]
    * strict full/gold 为 [1]
* budget 192：
    * 12/12 与 strict full token-exact
* budget 384：
    * 12/12 与 strict full token-exact

14.2 隔离检查

* StreamingLLM 与 job 4598：48/48 generated tokens、validity、metric 完全一致；
* strict full 与 job 4598 / Stage C：12/12 token-exact；
* 所有 prompt hashes 一致；
* parser/metric hashes 未变；
* Stage C tree hash 未变；
* 变化被可靠隔离到 H2O prefill correction。

14.3 Eviction trajectory

旧 H2O：

* prompt 超预算后每 token 在线 eviction；
* 平均约 534–876 次 prefill/decode eviction steps。

新 H2O：

1 × initial_prefill_selection
+
2–4 × decode_recurrent_selection

重要发现：

关键 region 的二值“是否完整保留”在修复前后变化不大，平均 retention ratio 也只小幅变化。

invalid 大幅下降主要来自：

* 完整 prompt score accumulation；
* 正确 initial heavy/recent selection；
* 更合理的 score trajectory。

不是来自：

* instruction protection；
* candidate-label 强制保留；
* prompt 修改；
* parser 修改；
* evaluator 修改。

⸻

15. 当前 Strict Method Verdict

15.1 StreamingLLM

Registry name：

streamingllm_strict_candidate

Audit verdict：

STRICT_ALGORITHMIC_REPRODUCTION_WITH_QWEN_ADAPTATION

建议 paper-facing name：

StreamingLLM reproduction adapted to Qwen2.5 RoPE/GQA using a correctness-oriented backend

仍有工程限制：

* correctness backend 较慢；
* batch size 1；
* 无 beam；
* 未做吞吐 kernel 优化；
* 不能直接宣称 latency speedup。

15.2 H2O

Registry name：

h2o_strict_candidate

必须使用：

prefill_mode = paper_style_full_prompt

更新后建议 audit verdict：

STRICT_ALGORITHMIC_REPRODUCTION_WITH_QWEN_ADAPTATION

建议 paper-facing name：

H2O with paper-style full-prompt initialization and Qwen GQA mean aggregation

不是 PAPER_EXACT，原因：

* GQA mean aggregation 是 Qwen-specific adaptation；
* batch size 1；
* 无 beam；
* runtime padding limitations；
* tokenwise correctness backend 未优化。

正式 alias 仍锁定：

strict_h2o

⸻

16. 当前 Budget 解释

后续实验中建议固定如下角色：

Budget 48

extreme stress setting

特点：

* retention ratio 极低；
* 容易删除 task/query/candidate regions；
* 可保留为 stress test；
* 不作为主实验默认 budget。

Budget 96

aggressive compression

Targeted revalidation 中：

* H2O 0 invalid；
* 11/12 token-exact；
* 1 个合法但错误的预测差异。

适合作为 aggressive sensitivity。

Budget 192

primary operating budget candidate

Targeted revalidation 中：

* H2O 0 invalid；
* 12/12 token-exact。

当前最推荐作为后续主预算候选。

Budget 384

high-retention control

Targeted revalidation 中：

* H2O 0 invalid；
* 12/12 token-exact。

用于判断高保留率下是否恢复 strict full。

固定 budget 之外，后续必须报告：

retention_ratio
= kv_budget / original_prompt_tokens

因为同一个 budget 对不同 prompt lengths 的压缩程度不同。

⸻

17. 当前 Readiness

当前项目可以接受：

READY_FOR_METHOD_SPECIFIC_PILOT

尚不能接受：

STRICT_REPRODUCTION_READY

也尚不能直接进入：

* 500-sample；
* full dataset；
* final paper table；
* latency benchmark；
* alias unlock。

当前最合理动作是先做 50-sample pilot，以确定：

* budget 192 是否稳定；
* budget 96 是否过于 aggressive；
* budget 384 是否必要；
* 各任务是否存在不同预算需求；
* H2O 与 StreamingLLM 的趋势是否稳定；
* 是否应该使用 fixed token budget 或 retention-ratio budget。

⸻

18. 下一阶段：50-Sample Method-Specific KV Budget Pilot

建议任务：

* LaMP-1
* LaMP-2
* LaMP-3
* LaMP-5
* LaMP-7

暂不包含 LaMP-4。

Prompt methods：

* rag
* proper_style_pag

Policies：

* full_kv_strict_backend
* streamingllm_strict_candidate
* h2o_strict_candidate

H2O 必须显式记录：

prefill_mode = paper_style_full_prompt

Budgets：

* 96
* 192
* 384

样本：

* 每任务 50 个；
* deterministic manifest；
* policy/budget 之间完全对齐；
* 不根据输出选样本；
* 不允许失败后换样本。

运行规模：

5 tasks
× 2 prompt methods
× 50 samples
= 500 prompt contexts

每个 context：

* strict full 一次；
* StreamingLLM 三个 budgets；
* H2O 三个 budgets。

总计：

500
+
500 × 2 × 3
=
3500 core model runs

建议 Slurm array 按：

task × prompt_method

拆成 10 个高层 shards，必要时再按 sample range 切分。

⸻

19. 50-Sample Pilot 的核心输出

必须报告：

* task score；
* compression delta；
* invalid prediction rate；
* null metric count；
* token-exact rate；
* prediction-exact rate；
* first-divergence rate；
* prompt tokens；
* retention ratio；
* no-compression count；
* prefill selection count；
* decode eviction count；
* peak CUDA memory；
* runtime；
* failure/fallback counts。

必须生成：

budget_192_assessment.json

判断：

* RECOMMEND_AS_PRIMARY
* RECOMMEND_WITH_TASK_EXCEPTIONS
* DO_NOT_RECOMMEND
* INCONCLUSIVE

Pilot 完成后的最高 readiness：

READY_FOR_MAIN_EXPERIMENT_DESIGN

仍不得自动设置：

STRICT_REPRODUCTION_READY

⸻

20. Pilot 后的决策树

情况 A：192 和 384 稳定

如果：

* invalid rate 很低；
* 无系统性任务失败；
* compression delta 可解释；
* H2O/StreamingLLM invariants 全部通过；

则：

1. 冻结 budget 192 为主预算；
2. 96 为 aggressive sensitivity；
3. 384 为 high-retention control；
4. 设计 100/500/full-scale 主实验；
5. 决定是否补 LaMP-4；
6. 重新评估正式 aliases 是否解锁。

情况 B：部分任务需要 384

如果部分任务在 192 下仍明显退化，而 384 恢复：

* 主结果可按统一 budget 192；
* 增加 task-specific 384 sensitivity；
* 或考虑 retention-ratio budget；
* 不应随意为每任务挑最好 budget。

情况 C：固定 budget 趋势混乱

如果不同 prompt lengths 导致固定 budget 不可比较：

下一阶段应设计 ratio-based budget：

* 10%
* 20%
* 40%
* 或与 absolute cap 组合。

情况 D：出现 correctness failure

如果出现：

* fallback；
* NaN；
* cache/position violation；
* H2O legacy mode；
* score invalid；
* prompt mismatch；

则停止 pilot，不扩大规模，先修复。

⸻

21. 仍然禁止的事项

当前禁止：

* 直接全量 LaMP；
* 直接 500-sample strict KV 主实验；
* 把 budget 48 作为唯一主预算；
* 修改 parser 使 invalid 输出合法；
* clamp LaMP-3 rating；
* 使用 instruction oracle 作为正式 baseline；
* 混入 old online-prefill H2O；
* 使用 h2o_shared；
* 使用 streamingllm_approx；
* 使用 window_kv；
* 修改 frozen full_kv v2；
* 修改 Stage C tree；
* 修改 fixed manifests；
* 自动解锁 strict aliases；
* 将 KV footprint reduction 解释为 latency improvement；
* 将 10/12/50-sample 结果称为最终性能结论。

⸻

22. 指标与 Delta 口径

对于 higher-is-better metrics：

compression_delta
= compressed_score - strict_full_score

对于 LaMP-3 MAE：

compression_delta
= strict_full_mae - compressed_mae

统一解释：

* positive：compressed 更好；
* zero：相同；
* negative：compression 退化。

Frozen SDPA 与 strict full：

backend_delta
= strict_full - frozen_sdpa

Backend delta 只作为诊断。

不能与 compression delta 混合。

⸻

23. 性能与效率口径

当前 strict backend 是：

correctness-oriented tokenwise backend

已观察：

* original one-shot SDPA prefill 更快；
* StreamingLLM strict candidate 约慢于 strict full；
* H2O strict candidate 更慢；
* 当前代码未进行 fused kernel 或吞吐优化。

当前可以正式报告：

* KV cache token budget；
* retained KV length；
* retention ratio；
* peak KV/cache-related memory；
* task performance；
* invalid output；
* correctness diagnostics。

当前不能直接声称：

* lower latency；
* higher throughput；
* end-to-end inference speedup。

后续如需要效率主张，必须另做 optimized backend 或明确区分 algorithmic memory saving 与当前 prototype runtime。

⸻

24. Slurm 工作规则

用户偏好：

1. Codex 准备代码与脚本；
2. 提交 Slurm；
3. 报告 job ID；
4. 报告 config、manifest 和预期输出目录；
5. 停止；
6. 用户自行回传成功或失败结果。

默认禁止：

* 持续运行 squeue；
* 长时间轮询；
* 自动等待任务完成；
* 自动修复并重新提交；
* 在同一 Codex 上下文内连续推进多个长阶段。

此前持续监控仅是由于连续报错的临时例外。

后续恢复 submit-and-stop。

⸻

25. 新 GPT 接手后的优先判断

新的 GPT 看到本 snapshot 后，应先判断用户当前提供的是什么：

如果用户提供 50-sample pilot 的 job ID

不要推测结果，只确认：

* job 已提交；
* 当前等待用户回传；
* 不启动新实验。

如果用户提供 pilot 完成结果

应先分析：

1. planned/completed runs；
2. invalid/null rate；
3. 96/192/384 趋势；
4. H2O paper-style prefill 是否始终生效；
5. StreamingLLM invariants；
6. strict-full alignment；
7. budget 192 assessment；
8. 是否达到 READY_FOR_MAIN_EXPERIMENT_DESIGN；
9. 是否需要 ratio-budget pilot；
10. 是否可以进入正式主实验设计。

如果 pilot 尚未提交

下一步应让 Codex：

* 准备 deterministic 50-sample manifest；
* 做 preflight；
* 做 2-sample GPU smoke；
* smoke 通过后提交 3500-run Slurm array；
* 报告 job ID 后停止。

⸻

26. 当前最终状态

截至 2026-07-21：

Prompt baseline v2:
FROZEN
Old approximate KV baselines:
REJECTED FOR STRICT PAPER CLAIMS
StreamingLLM model integration:
VALIDATED
StreamingLLM long-context:
PASS
H2O decode side-channel:
REFERENCE-EXACT
H2O old online prefill:
REJECTED
H2O paper-style prefill:
REFERENCE-VALIDATED
12-context targeted revalidation:
PASS
StreamingLLM audit:
STRICT_ALGORITHMIC_REPRODUCTION_WITH_QWEN_ADAPTATION
H2O audit:
STRICT_ALGORITHMIC_REPRODUCTION_WITH_QWEN_ADAPTATION
Formal strict aliases:
LOCKED
STRICT_REPRODUCTION_READY:
FALSE
Current readiness:
READY_FOR_METHOD_SPECIFIC_PILOT
Immediate next action:
50-sample Method-Specific KV Budget Pilot
Recommended primary budget candidate:
192
Aggressive sensitivity:
96
High-retention control:
384
Stress-only budget:
48

当前项目已经从“strict candidate 是否实现正确”推进到了：

在中等样本规模上确定 strict KV 方法的预算—性能—有效输出权衡，并冻结正式主实验设计。
model_lamp Project Snapshot

更新时间：2026-07-07
工作目录：/home/xiaopli2/rzh/model_lamp/

1. 当前项目目标

本项目围绕 LaMP 个性化任务，研究 Prompt-based Personalized AI Baselines 以及后续可能接入的 KV Cache Compression Robustness。

当前主线目标不是训练 personalized adapter，也不是复现 LoRA/PEFT/fine-tuning baseline，而是先按照 PROPER 主实验表结构，复现 prompt-based baseline：

* ICL
* RAG
* PAG

并在本地 LaMP 数据集上形成可控、可解释、可汇报的主实验表。

当前阶段的主实验目标是：

LaMP-1/2/3/4/5/7
× no_profile / ICL / RAG / PAG
× full_kv

其中：

* no_profile 作为 internal reference，用于计算 personalization gain；
* ICL / RAG / PAG 对应 PROPER 主表中的 prompt-based baselines；
* full_kv 作为主实验 KV 设置；
* pag_rag 暂不进入 PROPER-style 主表，后续可作为 extension / ablation；
* window_kv / streamingllm_approx / h2o_shared 暂时不进入主表，后续作为 KV compression robustness 扩展实验。

⸻

2. 当前实验全链路

当前主线实验链路为：

Local LaMP sample
→ data schema audit
→ task-specific prompt template
→ prompt-based personalization construction
   ├── no_profile
   ├── ICL
   ├── RAG
   └── PAG
→ Qwen2.5-7B-Instruct
→ full_kv generation
→ task-specific metric evaluation
→ PROPER-style prompt baseline table

后续 KV compression 扩展链路为：

Local LaMP sample
→ prompt-based personalization construction
→ Qwen2.5-7B-Instruct
→ prefill KV cache
→ KV policy
   ├── full_kv
   ├── window_kv
   ├── streamingllm_approx
   └── h2o_shared
→ decode
→ LaMP metrics
→ compression_drop / robustness analysis

但当前正式主线只做第一条链路，即 full_kv prompt baseline reproduction。

⸻

3. 当前已完成阶段

Stage 0：KV baseline suite 初步冻结

当前已有 KV methods：

* full_kv
* window_kv
* streamingllm_approx
* h2o_shared

当前约定：

* KV baseline suite 暂时冻结；
* 除非发现严重 bug，不继续修改 KV cache 主逻辑；
* streamingllm_approx 不是严格 StreamingLLM，只是 HuggingFace KV pruning 近似，实现为 sink + recent；
* h2o_shared 是 correctness-oriented H2O-style shared-index baseline，不应宣称已经实现真实显存节省；
* h2o_shared 可能依赖 output_attentions=True，sanity 中 peak memory 可能高于 full_kv。

⸻

Stage 1：Prompt-based × KV compression sanity 已跑通

曾经跑过一版：

outputs/prompt_kv_sanity_202606251543/

当时发现：

* 大部分 prompt 长度低于 kv_budget=1024，没有真正触发 compression；
* 只有 PAG prompt 超过 budget 并触发压缩；
* PAG 在 window / streaming / h2o 下出现明显性能崩塌；
* 需要判断 query / instruction 是否被 KV pruning 裁掉。

随后修复并运行 force-compress sanity：

outputs/prompt_kv_force_compress_202607061535/

force-compress 结论：

* 除 no_profile 外，ICL/RAG/PAG/PAG_RAG 的 compressed KV methods 均触发了压缩；
* debug_kv_retention.jsonl 显示 User Instruction 和 current query 均在 prompt tail，tail retention 检查通过；
* PAG 压缩崩塌仍部分存在，但不是因为 current query / instruction 被裁掉；
* 在 kv_budget=256 的强压缩设定下，大部分 prompt-based methods 明显掉分；
* PAG + H2O 在强压缩下相对 window/streaming 更稳，初步显示 content-aware retention 对 profile-heavy prompt 可能更有价值。

但该阶段目前只作为 KV robustness sanity / stress test，不作为 PROPER-style 主实验结论。

⸻

Stage 2：Local LaMP data audit 已完成

数据审计输出目录：

outputs/data_audit/lamp_schema_audit_202607061803/

关键文件包括：

lamp_schema_audit.json
lamp_schema_audit.md
lamp2_variant_audit.json
prompt_template_alignment.json
metric_mapping_audit.json
summary_for_proper_reproduction.md
sample_examples/

审计结论：

Task	Detected Type	Recommended Metrics	Prompt Status	Metric Status
LaMP-1	classification	accuracy, macro_f1	WARN	FAIL
LaMP-2	classification	accuracy, macro_f1	PASS	PASS
LaMP-3	rating_regression	mae, rmse	PASS	FAIL
LaMP-4	generation	rouge_1, rouge_l	PASS	PASS
LaMP-5	generation	rouge_1, rouge_l	PASS	PASS
LaMP-7	paraphrasing	rouge_1, rouge_l	WARN	PASS

最重要发现：

1. 本地 LaMP-2 是 article/news category classification，不是 PROPER 表中的 LaMP-2M movie-tagging variant。
2. LaMP-2 的本地 label 包括：
    * politics
    * sports
    * crime
    * education
    * entertainment
    * healthy living
    * etc.
3. 本地 LaMP-2 与 movie-tag label set 的 overlap 为 0.0。
4. 因此后续 LaMP-2 应命名为：

LaMP-2: Local Article/News Category Classification

不应命名为：

LaMP-2M: Personalized Movie Tagging

5. 本地 LaMP-2 可以用于复现 PROPER-style prompt baseline structure，但不能与 PROPER LaMP-2M 的绝对分数直接对齐。

⸻

Stage 3：Prompt template 和 metric mapping 已修复

根据 data audit，已修复：

LaMP-1

原问题：

* prompt 使用 fallback；
* metric mapping FAIL；
* 本地 history 是作者历史论文 title/abstract，不是历史 citation decisions。

当前修复：

* 已改为 lamp1_citation_identification；
* current prompt 包含 current citation query 和 candidates；
* 只要求输出 candidate label；
* 不额外泄露 gold；
* metric 使用 accuracy / macro_f1。

仍需注意：

LaMP-1 的 user history 是 author historical papers，而不是 historical citation decisions。
因此 ICL/RAG/PAG 不允许伪造：

Historical citation query:
User selected citation:

而应使用：

Historical paper:
Title: ...
Abstract: ...

或本地真实历史论文字段。

⸻

LaMP-2

当前结论：

* 本地 LaMP-2 是 article/news category classification；
* prompt 使用本地 label space；
* lamp2_label_space: auto；
* 不使用 movie-tag prompt；
* metric 使用 accuracy / macro_f1。

后续报告中必须注明：

Our local LaMP-2 is an article/news category classification variant, not the LaMP-2M movie-tagging variant shown in PROPER. Therefore, absolute scores are not directly comparable to PROPER LaMP-2M.

⸻

LaMP-3

原问题：

* 本地 LaMP-3 是 1–5 rating；
* 当前代码虽然计算 MAE/RMSE，但 main metric 仍偏 classification。

当前修复：

* main_metric=mae
* metric_direction=lower_is_better
* main_score=mae
* rmse 作为 secondary metric

personalization_gain 已按 lower-is-better 修正：

personalization_gain = no_profile_mae - current_mae

compression_drop 已按 lower-is-better 修正：

compression_drop = compressed_mae - same_prompt_full_kv_mae

也就是说：

* MAE 降低，gain 为正；
* MAE 增大，drop 为正。

⸻

LaMP-7

原问题：

* 当前 prompt 是 next-tweet generation；
* 本地任务实际是 tweet paraphrasing。

当前修复：

* 已改为 tweet paraphrasing prompt；
* uses_next_tweet_generation_prompt=false
* uses_paraphrasing_prompt=true

推荐语义：

Rewrite the following tweet in the user's writing style while preserving its original meaning.
Only output the rewritten tweet. Do not explain.
Original tweet:
{QUERY_TWEET}
Rewritten tweet:

⸻

Stage 4：template_metric_check 已通过

template_metric_check 最终结果为 PASS。

摘要：

Task	Template	Metric
LaMP-1	PASS	PASS
LaMP-2	PASS	PASS
LaMP-3	PASS	PASS
LaMP-4	PASS	PASS
LaMP-5	PASS	PASS
LaMP-7	PASS	PASS

Label leakage 检查：

* 所有任务 gold_label_in_current_instruction=false；
* 未发现当前样本 id 出现在自身 history；
* 闭集任务中 gold label 如果作为 candidate list 或 label choice 的一部分出现，不视为 leakage，但需要解释。

当前剩余 warning：

* LaMP-1 history 是历史论文 title/abstract，不是历史 citation label；
* 后续 ICL/RAG/PAG 应使用这些历史论文信息，不要伪造历史 query-answer label。

⸻

4. 当前正在进入的阶段

当前准备进入：

Stage 5: LaMP-1 History Formatting Safeguard
+
Stage 6: PROPER-style Prompt Baseline Full-KV Sanity

Stage 5：LaMP-1 History Formatting Safeguard

目的：

确保 LaMP-1 的 ICL/RAG/PAG 不伪造历史 citation decision。

需要检查：

* no_profile
* icl_recent
* rag
* pag

每种方法抽样构造 prompt，不调用 LLM 正式推理。

检查内容：

uses_author_paper_history = true
uses_fake_citation_decision_history = false
history_prompt_contains_title_or_abstract = true
history_prompt_contains_fake_user_selected_citation = false
current_prompt_contains_candidates = true
gold_label_in_current_instruction = false
prompt_tail_contains_user_instruction = true

预期输出目录：

outputs/data_audit/lamp1_history_format_safeguard_YYYYMMDDHHMM/

预期输出文件：

lamp1_history_format_safeguard.json
lamp1_history_format_safeguard.md
prompt_examples/

通过标准：

no_profile: PASS
icl_recent: PASS
rag: PASS
pag: PASS

如果该 safeguard 不通过，不能进入 full_kv 主实验。

⸻

Stage 6：PROPER-style Prompt Baseline Full-KV Sanity

在 LaMP-1 safeguard 通过后，运行：

LaMP-1/2/3/4/5/7
× no_profile / icl_recent / rag / pag
× full_kv

配置建议：

max_samples = 100
icl_k = 5
rag_k = 5
retriever = bm25
model = /home/xiaopli2/models/Qwen2.5-7B-Instruct
kv_methods = [full_kv]

暂不加入：

window_kv
streamingllm_approx
h2o_shared
pag_rag
OPPU
PER-PCS
MTA
PROPER
LoRA / PEFT

预期输出目录：

outputs/proper_prompt_baselines_fullkv_sanity_YYYYMMDDHHMM/

预期输出文件：

metrics.csv
summary.csv
proper_style_prompt_baseline_table.csv
proper_style_prompt_baseline_table.md
predictions/
debug_prompts/
profile_cache_check.json
summary_notes.md

目标主表结构：

Task	Metric	no_profile	ICL	RAG	PAG
LaMP-1: Personalized Citation Identification	Acc ↑	…	…	…	…
LaMP-1: Personalized Citation Identification	F1 ↑	…	…	…	…
LaMP-2: Local Article/News Category Classification	Acc ↑	…	…	…	…
LaMP-2: Local Article/News Category Classification	F1 ↑	…	…	…	…
LaMP-3: Personalized Product Rating	MAE ↓	…	…	…	…
LaMP-3: Personalized Product Rating	RMSE ↓	…	…	…	…
LaMP-4: Personalized News Headline Generation	R-1 ↑	…	…	…	…
LaMP-4: Personalized News Headline Generation	R-L ↑	…	…	…	…
LaMP-5: Personalized Scholarly Title Generation	R-1 ↑	…	…	…	…
LaMP-5: Personalized Scholarly Title Generation	R-L ↑	…	…	…	…
LaMP-7: Personalized Tweet Paraphrasing	R-1 ↑	…	…	…	…
LaMP-7: Personalized Tweet Paraphrasing	R-L ↑	…	…	…	…

⸻

5. 当前方法定义

no_profile

不使用用户历史，只使用当前 query / task instruction。

作用：

* internal baseline；
* 用于计算 personalization_gain。

⸻

ICL

从当前用户历史中选择若干条历史记录，作为 in-context examples 拼入 prompt。

当前主实验默认：

icl_strategy = recent
icl_k = 5

注意：

* LaMP-1 history 是 historical papers，不是 citation decisions；
* LaMP-1 ICL history 不应伪造成 query-answer；
* 其他任务如果 history 中真实有 query-answer pair，则可以作为 historical examples。

⸻

RAG

从当前用户自己的 history 中检索 top-k relevant history items，并拼入 prompt。

当前默认：

retriever = bm25
rag_k = 5

约束：

* 只允许从当前 user history 检索；
* 不允许跨用户检索；
* 不允许 current sample gold leakage；
* selected/retrieved history ids 需要写入 debug。

⸻

PAG

Profile Augmentation Generation。

流程：

user history
→ generate or load natural language user profile
→ prompt = User Profile + User History + User Instruction
→ LLM prediction

PAG 不是：

* adapter；
* PEFT；
* LoRA；
* fine-tuning；
* 普通 selector；
* PER-PCS / MTA / PROPER。

PAG prompt 结构必须保持：

### User Profile
{USER_PROFILE}
### User History
{USER_HISTORY}
### User Instruction
{TASK_INSTRUCTION}

其中 TASK_INSTRUCTION 必须在 prompt 尾部，current query 必须在 task instruction 内。

⸻

6. 当前 metric 约定

Task	Type	Main Metric	Direction	Secondary
LaMP-1	classification	accuracy	higher is better	macro_f1
LaMP-2	classification	accuracy	higher is better	macro_f1
LaMP-3	rating_regression	mae	lower is better	rmse
LaMP-4	generation	rouge_l or rouge_1	higher is better	rouge_1 / rouge_l
LaMP-5	generation	rouge_l or rouge_1	higher is better	rouge_1 / rouge_l
LaMP-7	paraphrasing	rouge_l or rouge_1	higher is better	rouge_1 / rouge_l

当前需要特别注意 LaMP-3：

main_score = mae
metric_direction = lower_is_better

LaMP-3 personalization_gain：

personalization_gain = no_profile_mae - current_mae

其他 higher-is-better 任务：

personalization_gain = current_main_score - no_profile_main_score

⸻

7. 当前重要风险和人工核对点

7.1 LaMP-1 history 语义

本地 LaMP-1 history 是 author historical papers，不是历史 citation decisions。

因此：

可以写：

Historical paper:
Title: ...
Abstract: ...

不可以伪造：

Historical citation query:
User selected citation:

这需要在 LaMP-1 safeguard 中确认。

⸻

7.2 LaMP-2 版本差异

本地 LaMP-2 是 article/news category classification。

不能写成：

LaMP-2M Personalized Movie Tagging

应写成：

LaMP-2 Local Article/News Category Classification

或：

LaMP-2 classification task under our local LaMP benchmark

后续可以复现 PROPER-style prompt-based baseline structure，但不能直接比较 LaMP-2M 的绝对分数。

⸻

7.3 PAG profile 质量

PAG 依赖 profile cache。

需要检查：

* profile 是否为空；
* profile 是否所有用户近似相同；
* profile 是否 task-specific；
* profile 是否过短；
* profile 是否包含 gold leakage；
* profile 是否与本地 task schema 匹配。

特别是：

* LaMP-1 profile 总结 historical papers / research topics；
* LaMP-2 profile 总结 article/news topic/category preference；
* LaMP-3 profile 总结 rating tendency；
* LaMP-7 profile 总结 tweet paraphrasing style。

⸻

7.4 force-compress 结果不能代表主实验

之前的 KV force-compress 使用 kv_budget=256，属于压力测试。

它显示：

* compression 确实发生；
* query/instruction 未被裁掉；
* 强压缩会严重破坏多数 prompt-based personalization；
* PAG + H2O 在强压缩下相对更稳。

但这不能用于判断 ICL/RAG/PAG 是否复现成功。
主实验必须基于 full_kv。

⸻

8. 当前禁止事项

当前阶段不要做：

* OPPU；
* PER-PCS；
* MTA；
* PROPER；
* PEFT / LoRA / adapter；
* group-level LoRA-MoE；
* 新 KV 方法；
* 修改已冻结 KV baseline；
* 把 PAG 写成 PEFT 或 adapter；
* 把 LaMP-2 强行改成 movie-tagging；
* 把 LaMP-1 历史论文伪造成 citation decisions；
* 在 PROPER-style 主表中加入 pag_rag；
* 在 full_kv 主实验中混入 window/streaming/h2o。

⸻

9. 下一步计划

Step 1：完成 LaMP-1 safeguard

运行：

sbatch scripts/submit_lamp1_history_format_safeguard.sh

预期：

LaMP-1 no_profile / icl_recent / rag / pag 全部 PASS

如果失败：

* 修复 LaMP-1 history formatter；
* 重新运行 safeguard；
* 直到 PASS。

⸻

Step 2：运行 PROPER-style full_kv sanity

运行：

sbatch scripts/submit_proper_prompt_baselines_fullkv_sanity.sh

目标：

LaMP-1/2/3/4/5/7
× no_profile/ICL/RAG/PAG
× full_kv
× max_samples=100

检查：

* 每个任务是否正常完成；
* no_profile / ICL / RAG / PAG 是否都有结果；
* LaMP-3 MAE 是否按 lower-is-better 计算 gain；
* LaMP-2 是否保持 local article/category 命名；
* LaMP-1 是否无 fake citation decision；
* debug_prompts 是否存在；
* profile_cache_check 是否正常。

⸻

Step 3：如果 sanity 正常，跑 larger/full dev

下一步可以把 max_samples 从 100 提高到更大，或跑 full dev：

LaMP-1/2/3/4/5/7
× no_profile/ICL/RAG/PAG
× full_kv
× full dev

⸻

Step 4：Prompt baseline ablation

主表稳定后再做：

ICL random vs recent
k = 1 / 3 / 5
RAG BM25 vs embedding
PAG profile length / cache quality

⸻

Step 5：KV compression robustness

在 full_kv prompt baseline 稳定后，再接回：

ICL/RAG/PAG
× full_kv/window_kv/streamingllm_approx/h2o_shared
× kv_budget = 256/512/768/1024

此时分析：

* compression_drop；
* budget curve；
* profile-heavy prompts 是否更依赖 content-aware retention；
* H2O-style shared-index 是否对 PAG 更稳。

⸻

10. 当前对外汇报口径

可以这样向师兄汇报：

目前我们已经完成了本地 LaMP 数据审计和 prompt template / metric mapping 修复。审计发现本地 LaMP-2 是 article/news category 分类版本，不是 PROPER 表中的 LaMP-2M movie-tagging，因此后续只复现 PROPER-style prompt-based baseline structure，不直接对齐 LaMP-2M 的绝对分数。
LaMP-1 的历史数据是作者历史论文，而不是历史 citation decision，因此我们增加了 safeguard，确保 ICL/RAG/PAG 使用 historical paper content，而不是伪造 historical citation query-answer。
当前下一步是先跑 LaMP-1 safeguard；通过后运行 LaMP-1/2/3/4/5/7 × no_profile/ICL/RAG/PAG × full_kv 的 sanity 主表。KV compression 已经有单独 sanity 证明链路可跑通，但暂时作为后续 robustness extension，不混入 PROPER-style 主实验。

⸻

11. 当前阶段判断

截至目前：

Data audit: DONE
Prompt template repair: DONE
Metric mapping repair: DONE
Template metric check: PASS
KV compression sanity: DONE, but treated as extension
LaMP-1 safeguard: NEXT
PROPER-style full_kv sanity: NEXT
Full dev main experiment: NOT STARTED
Prompt baseline ablation: NOT STARTED
KV robustness budget curve: NOT STARTED
Fine-tuning baselines: PAUSED

当前可以进入下一步，但必须先保证：

LaMP-1 safeguard PASS

然后再跑：

PROPER-style prompt baseline full_kv sanity
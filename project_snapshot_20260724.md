# Project Snapshot：LaMP Personalized Prompt Baselines and Strict KV Robustness

更新时间：2026-07-24  
项目路径：/home/xiaopli2/rzh/model_lamp/  
上一版快照：2026-07-21  
用途：供新 GPT/Codex 窗口快速恢复项目上下文、冻结结论和下一步边界。本文不是直接提交 Slurm 的 Prompt。

---

## 0. 一句话结论

与 2026-07-21 相比，项目已经完成了原计划的 50-sample strict KV method-specific pilot：

~~~
3500/3500 canonical records
3500 unique canonical keys
70/70 aggregate cells
10/10 shards PASS
~~~

随后 Stage A 已完成：parser v1 全局聚合、v1 artifact seal、207 条 invalid 的 gold-blind audit、deterministic parser v2 离线重解析，以及 retention/no-compression 分析均通过。

当前状态：

~~~
STAGE_A_COMPLETE
READY_FOR_STAGE_B_PROTOCOL_FREEZE
FULL_DATA_MODEL_RUN_NOT_STARTED
STRICT_REPRODUCTION_READY = false
~~~

当前不能直接提交全量模型任务。下一步是冻结 Stage B 的完整 evaluation universe、prompt-method 范围、paired strict-full 设计和全量 preflight。

---

## 1. 相比历史快照的进展

| 快照 | 当时状态 | 关键变化 |
|---|---|---|
| 2026-07-07 | 数据审计和 prompt baseline 仍在建立；KV compression 只是早期 sanity/extension。 | 修复了本地任务语义、metrics 和 LaMP-1 历史信息防泄漏问题。 |
| 2026-07-14 | full-KV baseline v2 已冻结；旧 approximate StreamingLLM/H2O 无法支撑论文主张；开始 strict KV reproduction。 | 建立 Qwen tokenwise strict backend，并开始验证 StreamingLLM/H2O candidates。 |
| 2026-07-21 | strict methods correctness 验证基本完成；H2O paper-style prefill 已修复；等待 3500-run pilot。 | 仍未有正式 pilot 结果，主 budget 尚未决定。 |
| 2026-07-24 | formal pilot 与 Stage A 均完成。 | 已证明 pilot 完整、invalid 不是简单 parser bug，并进入全量实验协议冻结阶段。 |

研究问题已经从：

~~~
strict StreamingLLM/H2O 是否实现正确？
~~~

推进到：

~~~
在完整 LaMP evaluation universe 中，
384 budget 下的 paired strict-full 结果能否复现 pilot 中的
task × prompt method × KV policy 交互？
~~~

---

## 2. 已冻结的研究口径

### 2.1 Task semantics

* LaMP-1：citation identification；只输出当前 query 的 candidate label；历史中禁止伪造 citation decision 或泄漏历史 gold。
* LaMP-2：本地 Article/News Category Classification，不是 LaMP-2M movie tagging；非法 label 保持 invalid。
* LaMP-3：1–5 rating prediction；主指标 MAE；不得 clamp、round 或把非法值映射到合法 rating。
* LaMP-4：full-KV baseline 已完成，但未纳入 50-sample strict pilot；是否进入 Stage B 需另行冻结。
* LaMP-5：冻结的开放式生成任务，使用 ROUGE-L。
* LaMP-7：tweet paraphrasing，不得回退为 next-tweet generation。

### 2.2 Prompt methods

~~~
no_profile
icl_recent
rag
majority_profile_pag
proper_style_pag
~~~

* no_profile：无 history、profile、retrieval。
* icl_recent：最近用户历史作为 in-context examples。
* rag：query-relevant retrieved history，不生成 profile。
* majority_profile_pag：旧的弱 profile-prior ablation，不能称 faithful PAG。
* proper_style_pag：Qwen-generated rich profile + top-1 BM25 history + current task input/instruction；是本地 PROPER/Tan-style approximation。

Stage B 已决定将 no_profile 和 icl_recent 加入完整数据主实验；默认完整方法集合为：

~~~
no_profile
icl_recent
rag
proper_style_pag
~~~

majority_profile_pag 继续作为弱 ablation 保留，但不自动扩展到完整 universe，除非另行授权。

### 2.3 Strict KV methods

正式方法为：

~~~
full_kv_strict_backend
streamingllm_strict_candidate
h2o_strict_candidate
~~~

StreamingLLM 是 Qwen RoPE/GQA adaptation 的 correctness-oriented reproduction；H2O 必须使用：

~~~
prefill_mode = paper_style_full_prompt
~~~

H2O 是带 Qwen GQA mean aggregation 的 adaptation，不是 PAPER_EXACT。当前 backend 适用于 correctness、KV footprint 和 robustness，不支持 latency/throughput speedup claim。

以下方法不进入当前主实验：

~~~
streamingllm_approx
h2o_shared
window_kv
legacy H2O online prefill
~~~

### 2.4 Metric delta

对于 accuracy、ROUGE-L 等 higher-is-better 指标：

~~~
compression_delta = compressed_score - strict_full_score
~~~

对于 LaMP-3 MAE：

~~~
compression_delta = strict_full_mae - compressed_mae
~~~

统一解释为：正值表示按任务 metric direction 更好，负值表示退化。backend_delta = strict_full - frozen_sdpa_full 只作 backend 诊断，不能和 compression delta 混用。

---

## 3. 07-21 之后完成的正式 3500-run Pilot

Formal root：

~~~
/home/xiaopli2/rzh/model_lamp/outputs/strict_kv_method_specific_pilot_50sample_dual_gpu_20260722164046/
~~~

Slurm batches：

~~~
Batch 1：4728_0、4762_1..3
Batch 2：4766_4..7
Batch 3：4792_8..9
~~~

所有实际 element 均为 COMPLETED 0:0。

实验矩阵：

~~~
5 tasks × 2 methods × 50 contexts × 7 runs = 3500 runs
~~~

每个 context：

~~~
1 strict full
3 StreamingLLM：96/192/384
3 H2O：96/192/384
~~~

全量只读核验：

~~~
500 strict-full records
1500 StreamingLLM records
1500 H2O records
70/70 unique aggregate cells
10/10 shards PASS
每个 shard 350/350 records、7/7 cells
所有 progress：status=COMPLETED、active_workers=0
~~~

运行不变量：

~~~
fallback = 0
parser_error = 0
H2O score/cache/prefill violation = 0
StreamingLLM retention/position/cache violation = 0
H2O prefill_mode = paper_style_full_prompt
shared_prefill = off
~~~

Pilot 使用已验证的双 GPU durable runner：2 GPUs per Slurm task、2 independent context workers、逐 record 持久化、heartbeat/progress、timing 和 safe resume。工程 smoke Job 4725 已通过；本 formal pilot 也已全部完成。

---

## 4. Formal Pilot 的质量结论

### 4.1 384-budget 关键结果

| Task / method | Strict full | StreamingLLM-384 Δ | H2O-384 Δ |
|---|---:|---:|---:|
| LaMP-1 PAG accuracy | 0.48 | +0.10 | +0.02 |
| LaMP-1 RAG accuracy | 0.52 | -0.46 | 0.00 |
| LaMP-2 PAG accuracy | 0.76 | 0.00 | 0.00 |
| LaMP-2 RAG accuracy | 0.78 | -0.02 | 0.00 |
| LaMP-3 PAG MAE | 0.26 | -0.08 | 0.00 |
| LaMP-3 RAG MAE | 0.34 | +0.042 | 0.00 |
| LaMP-5 PAG ROUGE-L | 0.4475 | -0.0085 | -0.0309 |
| LaMP-5 RAG ROUGE-L | 0.4239 | -0.0355 | -0.0081 |
| LaMP-7 PAG ROUGE-L | 0.3683 | -0.0023 | -0.0006 |
| LaMP-7 RAG ROUGE-L | 0.4013 | 0.00 | 0.00 |

结论不是“压缩普遍提升性能”。个别正 delta 是独立生成分歧带来的样本级波动；LaMP-5/7 仍有局部反例，整体存在 task × prompt method × policy 交互。

### 4.2 Policy/budget 稳定性

| Policy / budget | Better / equal / worse cells | Prediction exact-match | Invalid |
|---|---:|---:|---:|
| H2O 96 | 1 / 2 / 7 | 54.2% | 12 |
| H2O 192 | 1 / 4 / 5 | 62.8% | 5 |
| H2O 384 | 1 / 6 / 3 | 84.8% | 1 |
| StreamingLLM 96 | 3 / 0 / 7 | 27.6% | 91 |
| StreamingLLM 192 | 3 / 2 / 5 | 42.6% | 50 |
| StreamingLLM 384 | 2 / 2 / 6 | 66.8% | 47 |

全量 pilot 有 207 条 parsed_but_invalid_prediction，主要来自 StreamingLLM。它们均按冻结 parser/metric 记录，没有样本替换、gold-based correction 或结果修正。

### 4.3 384 的当前解释

Stage A 的实际压缩分析显示：

~~~
H2O 96/192/384 no-compression = 0/0/114
StreamingLLM 96/192/384 no-compression = 0/0/114
384 no-compression = 114/500 = 22.8%
384 actually-compressed = 386/500 = 77.2%
~~~

384 不是纯 no-compression control，但 22.8% 不能忽略。后续必须同时报告：

~~~
ALL_RECORDS
ACTUALLY_COMPRESSED
NO_COMPRESSION
~~~

---

## 5. Stage A 已完成

Stage A output root：

~~~
/home/xiaopli2/rzh/model_lamp/outputs/strict_kv_method_specific_pilot_50sample_dual_gpu_20260722164046/stage_a_pilot_seal_20260724082727/
~~~

主要产物：

~~~
stage_a_report.json
stage_a_report.md
stage_a_executive_summary.md
stage_b_readiness.json
stage_a_test_report.json
parser_v1_global_aggregate.json
canonical_record_index.jsonl
v1_seal/artifact_manifest.json
invalid_audit/gold_blind_invalid_records.jsonl
parser_v2_test_report.json
~~~

### 5.1 Preflight 与 v1 seal

~~~
STAGE_A_PREFLIGHT_PASS
3500/3500 records
3500/3500 unique keys
70/70 cells
207 parser-v1 invalid
~~~

原始 formal records、prompt、manifest、metric、KV 实现和 Slurm provenance 未被修改；本地与原始 records hash verification 均 PASS。

### 5.2 207 invalid 的 gold-blind audit

Audit schema PASS，无 gold、metric、correctness、strict sibling prediction 等泄漏字段。

| 类别 | 数量 |
|---|---:|
| EMPTY_OR_NONANSWER | 160 |
| OUT_OF_LABEL_SPACE | 30 |
| SEMANTIC_PARAPHRASE_ONLY | 16 |
| AMBIGUOUS_MULTIPLE_LEGAL_OUTPUTS | 1 |
| Recoverable by conservative canonicalization | 0 |

结论：207 条不是简单的空格、引号或 Markdown wrapper 问题，而是压缩后真实出现的空答案、非法 label-space 输出、不可确定的语义输出或多答案冲突。

### 5.3 Parser v2

新增模块：

~~~
/home/xiaopli2/rzh/model_lamp/src/evaluation/canonical_parser_v2.py
~~~

版本：parser_v2_canonicalized 2.0.2  
SHA256：a031df8fa83c78b7f2a2fe18a0eaf3d928aed96b6effde9ed31fbb4d46339178

状态：

~~~
offline-only
runner default off
~~~

v2 tests PASS；3500-record overlay PASS；missing/duplicate=0；raw-generation hashes 一致；3293 个 v1-valid predictions 无 discrepancy。v2 对 207 invalid 的 recovery 为 0/207。

70/70 cells 的 v1/v2 metric、invalid count、policy ranking 和 384 主要趋势均未变化。因此不再需要继续修 parser，也不允许将 v2 接入正式 runner。

### 5.4 Retention/压缩分析

500 unique contexts 的 prompt tokens：

~~~
min=205, p25=378, p50=583, p75=889,
p90=1395, p95=1615, max=4222
~~~

Stage A 已按实际 telemetry 区分 prefill compression、decode compression、ever-compressed 和 no-compression；不能只用 prompt_tokens > budget 猜测。样本 113 / LaMP-2 RAG / H2O-384 被正确识别为 paper-style prefill valid、no compression、no eviction。

Stage A 状态：

~~~
PARSER_V1_GLOBAL_AGGREGATION_COMPLETE
PARSER_V1_ARTIFACTS_SEALED
GOLD_BLIND_INVALID_AUDIT_COMPLETE
DETERMINISTIC_PARSER_V2_FROZEN_OFFLINE_ONLY
PARSER_V2_OFFLINE_REPARSE_COMPLETE
PARSER_V1_V2_DUAL_EVALUATION_COMPLETE
RETENTION_AND_COMPRESSION_ANALYSIS_COMPLETE
STAGE_B_NOT_STARTED
READY_FOR_STAGE_B_REVIEW
~~~

11 项 CPU unit tests 和 13 项 aggregation/seal/audit/overlay/retention 集成检查全部 PASS。

---

## 6. 已冻结的 Stage B 设计决定

### 6.1 完整数据 universe

Stage B 的“全部样本”必须定义为每个任务的：

~~~
full labeled evaluation universe
~~~

不能模糊地把 train/dev/test 混成 all LaMP data。必须冻结 split、gold availability、sample ID 唯一性、history 完整性、排除原因和泄漏检查。

旧 500-sample full-KV baseline 仅用于 overlap regression；不能代替完整 universe 中每个样本的新 strict-full reference。

### 6.2 完整数据方法集合：加入 ICL 和 no_profile

Stage B 主实验方法集合已决定为：

~~~
no_profile
icl_recent
rag
proper_style_pag
~~~

其中 ICL 是冻结的 icl_recent，不是临时重新设计的 ICL sampling。四种方法分别提供非个性化 control、recent-history ICL、retrieval personalization 和 profile-based personalization。

majority_profile_pag 仍是弱 profile-prior ablation，不自动纳入全量主实验。

### 6.3 每个完整样本必须 paired strict-full

对于每个 task-method-sample，必须执行：

~~~
1 × full_kv_strict_backend
1 × streamingllm_strict_candidate @ budget 384
1 × h2o_strict_candidate @ budget 384
~~~

三者共享完全相同的 prompt text/hash、token IDs、retrieval/profile artifacts、generation config、gold、parser 和 metric。strict full 每个 sample 只能运行一次，并作为两个 compressed policies 的 reference。

### 6.4 Budget 384：完整数据主实验必须运行

Stage B 将 384 冻结为：

~~~
PRIMARY_HIGH_RETENTION_OPERATING_POINT
~~~

它不是“全局最佳预算”或“强压缩预算”。所有 full-data reports 必须分为 ALL_RECORDS、ACTUALLY_COMPRESSED 和 NO_COMPRESSION；384 的 22.8% no-compression 约束结果解释，但不阻止其作为主实验 budget。

96/192 暂不自动扩展到完整 universe；它们保留为 pilot sensitivity/stress evidence。后续若补跑，必须单独授权和重新规划成本。

### 6.5 双轨评价与 shared prefill

~~~
Primary = parser v1 strict-format evaluation
Sensitivity = parser v2 canonicalized-answer evaluation
shared_prefill_mode = off
~~~

parser v2 只能离线使用。可以共享 CPU-side tokenization/immutable metadata 和 strict-full reference，但不能共享未经 exact A/B 验证的 GPU prefill KV state。

---

## 7. Stage B 下一步操作顺序

Stage B 必须按以下顺序推进：

1. 冻结每个 LaMP task 的 full labeled evaluation universe；记录 split、sample IDs、gold、history、eligibility、exclusion reason。
2. 标记 pilot 50 与 confirmatory remainder，使完整 benchmark 结果和非 pilot 结果都可报告。
3. 为四种方法生成完整 prompt artifacts：no_profile、icl_recent、rag、proper_style_pag；冻结 retrieval、profile、ICL examples、candidate/label spaces、token IDs、prompt hashes 和 generation config。
4. 做旧 500-sample overlap regression：比较 sample IDs、prompt hashes、token IDs、strict-full predictions 和 metrics；任何差异先解释，不能覆盖旧 baseline。
5. 生成 workload-balanced subshards；依据 prompt tokens、generation upper bound、task type 和 pilot timing，尽量把单 subshard 控制在 6–12h，且不超过 24h。
6. 对真实全量 artifacts 做小型 GPU preflight，覆盖每个 task/method、最短/最长 prompt、空或极短 history、特殊 Unicode、label-space 边界、真实 compression/no-compression，并检查 H2O paper-style prefill、384、strict-full alignment、durability、heartbeat 和 resume。
7. 只有 preflight 全部 PASS 后，按服务器限制分批提交全量任务。

运行工程配置继续使用已通过的：

~~~
2 GPUs per Slurm task
2 independent context workers
array concurrency = 1
incremental record persistence = on
heartbeat/progress = on
safe resume = on
shared prefill = off
~~~

用户偏好的 Slurm 工作流仍然有效：Codex 准备/提交、报告 Job ID 和输出路径后停止；用户反馈状态；Codex 不持续轮询、不自动修复、不自动提交下一批。

---

## 8. 明确停止边界

### 当前阶段停止点

~~~
STAGE_A_COMPLETE
→ STAGE_B_PROTOCOL_FREEZE
→ FULL_DATA_PREFLIGHT
→ 用户明确授权后才提交模型任务
~~~

### 不能做的事

* 不能继续修改 parser v1、metrics、prompt semantics 或 KV algorithm。
* 不能继续“修复”207 invalid；不能用 gold、sibling prediction 或 semantic mapping 纠正。
* 不能把 parser v2 接入正式 runner。
* 不能用旧 500-sample SDPA full-KV 代替全量 strict-full。
* 不能根据 pilot 或全量中间结果改方法、预算或样本。
* 不能把 majority_profile_pag 与 proper_style_pag 合并。
* 不能把 no-compression 样本全部解释成 compression robustness。
* 不能把 correctness backend runtime 解释为 latency/throughput improvement。
* 不能启用 shared GPU prefill，不能引入旧 approximate methods、legacy H2O 或 budget 48 到 Stage B 主实验。
* 不能在 full universe、prompt artifacts 和 preflight 未冻结前提交全量模型任务。
* 不能一次性绕过服务器提交/并发/GPU 限制，不能自动推进后续 batch。
* 不能更新 strict aliases、生成最终论文主表或声称 STRICT_REPRODUCTION_READY。

### 必须停止并报告的情况

如果 full universe、gold/split、prompt hashes、old-500 overlap、paired strict-full coverage、384 workload、GPU/resume/heartbeat preflight 任一项不清楚或失败，必须停在 Stage B 对应步骤。出现 prompt mismatch、fallback、NaN/Inf、cache/position violation、duplicate/missing records、H2O 非 paper-style prefill 或资源违规时，不得扩大实验。

---

## 9. 当前状态表

| 模块 | 状态 |
|---|---|
| 数据审计与任务语义 | FROZEN |
| Prompt baseline v2 | FROZEN，6 tasks × 5 methods × 500 samples |
| proper_style_pag | FROZEN，本地 Qwen-based approximation |
| Strict full backend | VALIDATED，作为 compressed reference |
| StreamingLLM strict candidate | VALIDATED，Qwen-adapted correctness reproduction |
| H2O strict candidate | VALIDATED，必须 paper-style full-prompt prefill |
| Old approximate KV methods | REJECTED for strict paper claims |
| Formal 3500-run pilot | COMPLETE，3500/3500 records |
| Stage A seal/audit/reparse | COMPLETE，全部 PASS |
| Parser v1 | FROZEN，primary |
| Parser v2 | FROZEN，offline-only sensitivity，0/207 recovered |
| Stage B methods | FROZEN as no_profile, icl_recent, rag, proper_style_pag |
| Stage B paired strict-full | REQUIRED for every complete sample |
| Stage B primary budget | 384，MUST RUN |
| Full evaluation universe | NOT YET FROZEN |
| Stage B protocol/preflight | NOT YET COMPLETE |
| Full-data model run | NOT STARTED |
| Shared prefill | OFF |
| Strict aliases | LOCKED |
| STRICT_REPRODUCTION_READY | FALSE |
| Final paper table | NOT READY |

---

## 10. 供新窗口快速接手的摘要

当前不是继续调试 strict KV backend，也不是继续修改 invalid parser。正式 pilot 已完成，Stage A 已通过，核心发现是：207 invalid 中 0 条可由保守 parser v2 恢复；384 下 77.2% contexts 实际发生 compression，22.8% no-compression；H2O 在 pilot 中通常比 StreamingLLM 更接近 strict-full，但不能声称跨所有 task/method 统一更优。

新窗口的第一项任务应是生成并执行 Stage B protocol freeze/preflight 设计：完整 labeled evaluation universe、四种方法（no_profile、icl_recent、rag、proper_style_pag）、每个完整样本的 strict-full paired reference、384 主预算、parser v1/v2 双轨、workload-balanced shards 和真实数据 preflight。完成这些之前不得提交全量模型任务。

供师兄汇报的简短表述：

> 我们已经完成严格 KV 方法在 50-sample pilot 上的 3500-run 全量执行和封存。结果显示 invalid 主要是压缩导致的任务约束/合法输出空间丢失，而不是 parser wrapper 问题；H2O 在 384 operating point 下整体更接近 strict full，但存在 task 和 personalization method 交互。下一步将把实验扩展到完整 labeled LaMP evaluation universe，加入 no-profile 与 recent-ICL control，并为每个样本建立 strict-full paired reference，以 384 作为主实验预算。

---

## 11. 关键路径

历史参考快照：

~~~
/mnt/data/project_snapshot_20260707.md
/mnt/data/project_snapshot_20260714.md
/mnt/data/project_snapshot_20260721.md
~~~

当前 Stage A：

~~~
/home/xiaopli2/rzh/model_lamp/outputs/strict_kv_method_specific_pilot_50sample_dual_gpu_20260722164046/stage_a_pilot_seal_20260724082727/
~~~

关键文件：

~~~
stage_a_report.json
stage_a_report.md
stage_a_executive_summary.md
stage_b_readiness.json
stage_a_test_report.json
parser_v1_global_aggregate.json
canonical_record_index.jsonl
v1_seal/artifact_manifest.json
invalid_audit/gold_blind_invalid_records.jsonl
parser_v2_test_report.json
~~~

新增 parser：

~~~
/home/xiaopli2/rzh/model_lamp/src/evaluation/canonical_parser_v2.py
~~~

---

## 12. 最终状态标签

~~~
PROMPT_BASELINE_V2_FROZEN
FORMAL_3500_RUN_PILOT_COMPLETE
PARSER_V1_ARTIFACTS_SEALED
GOLD_BLIND_INVALID_AUDIT_COMPLETE
PARSER_V2_OFFLINE_ONLY_AND_FROZEN
RETENTION_ANALYSIS_COMPLETE
STAGE_A_COMPLETE
STAGE_B_NOT_STARTED
READY_FOR_STAGE_B_PROTOCOL_FREEZE
FULL_DATA_PRIMARY_BUDGET = 384
FULL_DATA_METHODS = no_profile, icl_recent, rag, proper_style_pag
STRICT_FULL_PAIRED_REFERENCE = REQUIRED_FOR_EVERY_COMPLETE_SAMPLE
SHARED_PREFILL = OFF
STRICT_REPRODUCTION_READY = FALSE
FINAL_PAPER_TABLE = NOT_READY
~~~


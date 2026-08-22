# Project Snapshot：Personalized AI × KV Cache Compression — Stage C0-B1 → B2

更新时间：2026-08-15（UTC+8）  
项目路径：`/home/xiaopli2/rzh/model_lamp/`  
Baseline 基准 Git commit：`e0795fed46cac265f85b2fc21ab10f3311723ed7`  

上一版主快照：

```text
project_snapshot_20260729_baseline_to_innovation.md
```

本快照整合：

```text
project_snapshot_20260729_baseline_to_innovation.md
思路收敛_0814.docx
Stage C0-A Offline Evidence Mining
Stage C0-A.1 Clarification
Stage C0-B Protocol v1.1
Job 5096 Stage C0-B1 Q/K Diagnostic
```

用途：

> 供新的 GPT / Codex 窗口恢复当前实验与科学推理状态。  
> 本文件应作为 2026-08-15 之后 Stage C 方法创新阶段的主要 project authority。  
> 历史 snapshot 用于 provenance，不得用旧 snapshot 覆盖本文件已经更新的结论。

---

# 0. 一句话结论

项目已经从：

```text
Baseline reproduction
```

正式推进到：

```text
Stage C — Personalized KV Compression
Mechanism Identification and Method Innovation
```

Baseline 已基本冻结，Stage C 已完成：

```text
C0-A   Semantic-region offline evidence mining
C0-A.1 Clarification
C0-B   Quest-inspired Q/K diagnostic protocol freeze
C0-B1  50-context GPU mechanism discovery
```

Job 5096 已成功完成并通过全部 post-run validation。

当前最重要的科学状态不是：

```text
“Query relevance 与 personalization relevance 是两套完全不同的变量”
```

而是：

```text
Current-query relevance
与
personalization-conditioned relevance

高度相关，
但并不完全可互换。
```

B1 中：

```text
Query–Personalization Top-10% Jaccard = 0.781
Query–Personalization Spearman       = 0.904
```

说明二者存在大量 shared utility。

但进一步细分：

```text
Query ↔ Profile
Jaccard  = 0.664
Spearman = 0.831

Query ↔ Retrieved History
Jaccard  = 0.796
Spearman = 0.905
```

表明：

```text
profile/global-persona information
相比 query-retrieved history
包含更明显的 query-complementary utility。
```

因此当前方法方向需要从早期：

```text
Query budget
+
Persona budget
```

修正为：

```text
Protected Core
+
Shared Query–Persona Utility
+
Query-specific Complement
+
Persona-specific Complement
```

同时，原先：

```text
Concentrated → Top-K
Distributed  → Coverage
```

的 hard binary routing 目前只有弱到中等机制信号，尚未得到 confirmatory evidence。

下一步唯一主要科研动作：

```text
Stage C0-B2
200-context preregistered confirmatory Q/K diagnostic
```

B2 完成并正式判断 H2/H3 后，才允许进入 Stage C1 method design。

---

# 1. 当前项目总状态

```text
PROJECT_PHASE = STAGE_C_METHOD_INNOVATION

PROMPT_BASELINE_V2_FROZEN = true
STRICT_STREAMINGLLM_REPRODUCTION_VALIDATED = true
STRICT_H2O_REPRODUCTION_VALIDATED = true

FORMAL_3500_RUN_PILOT_COMPLETE = true
STAGE_A_COMPLETE = true

STAGE_B_PROTOCOL_FROZEN = true
STAGE_B3_ACCEPTED_AFTER_VALIDATOR_CORRECTION = true
STAGE_B4_FULL_DATA_EXECUTION_COMPLETE = false

STAGE_C0_A = COMPLETE
STAGE_C0_A1 = COMPLETE
STAGE_C0_B_PROTOCOL_V1_1 = FROZEN
STAGE_C0_B_GPU_B1 = COMPLETE_AND_VALIDATED
STAGE_C0_B_GPU_B2 = NOT_STARTED
STAGE_C1_METHOD_DESIGN = NOT_STARTED

BASELINE_ARTIFACTS = READ_ONLY
NEW_METHOD_IMPLEMENTATION = NOT_STARTED
```

---

# 2. Baseline：Prompt-based Personalization

当前 primary tasks：

```text
LaMP-1
LaMP-2
LaMP-3
LaMP-5
LaMP-7
```

LaMP-4：

```text
EXCLUDED_PENDING_STRICT_PILOT
```

主要 prompt methods：

```text
no_profile
icl_recent
rag
proper_style_pag
```

其中：

```text
no_profile
= current task only

icl_recent
= recent user-history ICL

rag
= query-relevant retrieved history

proper_style_pag
= Qwen-generated rich profile
  + frozen top-1 BM25 history
  + current task
```

`proper_style_pag` 是本地 Qwen-based PROPER/Tan-style approximation，不是 paper-exact implementation。

---

# 3. 500-sample Full-KV Prompt Baseline

旧 full-KV baseline：

| Task / Metric | No Profile | ICL | RAG | Proper PAG |
|---|---:|---:|---:|---:|
| LaMP-1 Acc ↑ | 0.444 | 0.216 | 0.510 | 0.544 |
| LaMP-2 Acc ↑ | 0.572 | 0.666 | 0.746 | 0.756 |
| LaMP-3 MAE ↓ | 0.464 | 0.432 | 0.256 | 0.296 |
| LaMP-5 ROUGE-L ↑ | 0.367 | 0.387 | 0.400 | 0.428 |
| LaMP-7 ROUGE-L ↑ | 0.391 | 0.401 | 0.402 | 0.374 |

已有 baseline observation：

```text
LaMP-1:
RAG / PAG 有效，ICL 较弱

LaMP-2:
personalization 基本稳定有效

LaMP-3:
RAG 最优，存在明显 preference-calibration utility

LaMP-5:
rich profile 对 scholarly title generation 有帮助

LaMP-7:
proper PAG 反而弱于 RAG / ICL
```

因此：

```text
personalization information 并非同质信息。
```

不同任务对：

```text
retrieved history
profile
recent examples
style
preference calibration
```

的依赖明显不同。

---

# 4. Strict KV Baseline

正式 strict KV conditions：

```text
full_kv_strict_backend
streamingllm_strict_candidate
h2o_strict_candidate
```

StreamingLLM：

```text
sink + recency
```

H2O：

```text
historical attention heavy hitters
+ recency
```

H2O 必须保持：

```text
prefill_mode = paper_style_full_prompt
```

全局：

```text
shared_prefill = off
```

二者均属于：

```text
STRICT_ALGORITHMIC_REPRODUCTION_WITH_QWEN_ADAPTATION
```

不允许声称：

```text
paper-exact serving implementation
latency speedup
throughput improvement
optimized serving kernel
```

---

# 5. Formal 3,500-run Pilot

实验：

```text
5 tasks
× 2 methods (RAG / proper_style_pag)
× 50 contexts
× 7 conditions

= 3,500 runs
```

每个 context：

```text
strict-full

StreamingLLM:
96
192
384

H2O:
96
192
384
```

完整性：

```text
3500 / 3500 records
fallback = 0
parser_error = 0
KV invariant violation = 0
```

384：

```text
77.2% actually compressed
22.8% no compression
```

因此 384 定义为：

```text
PRIMARY_HIGH_RETENTION_OPERATING_POINT
```

而不是：

```text
strong compression setting
```

所有正式解释必须区分：

```text
ALL_RECORDS
ACTUALLY_COMPRESSED
NO_COMPRESSION
```

---

# 6. Formal Pilot 的核心 baseline observation

不同：

```text
task
× personalization method
× policy
× budget
```

存在明显 interaction。

典型现象：

```text
LaMP-1 RAG
StreamingLLM 严重退化
H2O 接近 strict-full

LaMP-2
整体更 robust

LaMP-3
StreamingLLM 在低 budget 下明显不稳定
H2O 更接近 strict-full

LaMP-5
两种 policy 均有持续生成质量退化

LaMP-7
整体相对 robust，但 PAG 具有特殊 decode-time behavior
```

因此已经排除：

```text
one universal task-agnostic KV policy
```

能够统一解决所有 personalized prompts 的简单故事。

---

# 7. Invalid Prediction：修正后的正式口径

Stage A：

```text
TOTAL parsed_but_invalid_prediction = 207
```

分类：

```text
EMPTY_OR_NONANSWER                   = 160
OUT_OF_LABEL_SPACE                   = 30
SEMANTIC_PARAPHRASE_ONLY             = 16
AMBIGUOUS_MULTIPLE_LEGAL_OUTPUTS     = 1
```

parser-v2 conservative recovery：

```text
0 / 207
```

因此 invalid：

```text
不是 parser wrapper failure。
```

但必须修正旧《思路收敛_0814》中的强表述：

错误/过强表述：

```text
“207 invalid 集中在 LaMP-3，
本质上都是 task constraint / label-space 丢失。”
```

当前更准确结论：

```text
206 compressed invalid
+
1 strict-full invalid
=
207 total
```

一些 strata 显示：

```text
constraint-bearing region retention loss
与 invalid output 有明显 association
```

特别是：

```text
LaMP-2 PAG / Streaming @96

LaMP-3 RAG / Streaming @96
```

但：

```text
LaMP-1 high-invalid cells
没有稳定 coarse-region loss association。
```

因此当前 failure mechanism 至少不能只写成一种。

---

# 8. Personalized KV Failure：当前三类机制

目前更合理的问题分解：

```text
                 Personalized KV Failure
                           │
          ┌────────────────┼────────────────┐
          ↓                ↓                ↓
   Region-level       Within-region      Decode-time
   coverage loss      selection loss      erosion
          │                │                │
      LaMP-3?           LaMP-1?        LaMP-7 PAG?
```

## 8.1 Region-level coverage loss

部分任务需要同时保留：

```text
instruction
current input
rating scale
candidate / label
output constraint
history
```

LaMP-3 是当前证据最明显的 case。

---

## 8.2 Within-region selection loss

LaMP-1 是核心反例：

```text
StreamingLLM current-query retention
> H2O current-query retention

但：

StreamingLLM strict-full fidelity
<< H2O
```

因此：

```text
保留 query 本身
≠
保留 query 真正需要的 history evidence。
```

这构成 Quest-style query-conditioned page selection 的主要 motivation。

---

## 8.3 Decode-time personalization erosion

C0-A.1：

```text
DECODE_ONLY_COUNT = 36
```

全部：

```text
LaMP-7
× proper_style_pag
× budget 384
```

其中：

```text
StreamingLLM = 18
H2O          = 18
```

定义：

```text
ever_compressed = true
prefill_compressed = false
decode_compressed = true
prompt_over_budget = false
prefill_evicted_tokens = 0
decode_eviction_count > 0
```

因此：

```text
prefill 时 personalized context 完整
→ decode 过程中才发生 KV erosion
```

这是一个独立 temporal failure dimension。

当前 Stage C 主方法暂不扩大 scope 解决这一问题，但必须保留为 later analysis。

---

# 9. Stage C0-A：Offline Evidence Mining

Output root：

```text
/home/xiaopli2/rzh/model_lamp/outputs/
stage_c0_a_offline_20260811_002307/
```

状态：

```text
STAGE_C0_A_STATUS = COMPLETE

INPUT_SEAL_STATUS = PASS
INPUT_MANIFEST_ENTRY_COUNT = 3884

FORMAL_PILOT_ANALYZED_RECORD_COUNT = 3500
FORMAL_PILOT_ANALYZED_CONTEXT_COUNT = 500

FORMAL_COMPRESSED_POLICY_RECORD_COUNT = 3000
ACTUALLY_COMPRESSED_COUNT = 2772
NO_COMPRESSION_COUNT = 228

REGION_ANNOTATION_COVERAGE = 1.0
ANNOTATED_FROZEN_TOKEN_COUNT = 396069
```

正式 attribution：

```text
TOTAL_TOKEN_ACCOUNTING_COVERAGE
= 1.0

EXACT_UNAMBIGUOUS_ATTRIBUTION_RATE
= 0.9954654366

BOUNDARY_AMBIGUOUS_RATE
= 0.0045345634
```

因此：

```text
100% token accounting
≠
100% unique semantic assignment
```

约：

```text
0.45%
```

token 存在 region-boundary ambiguity。

---

# 10. Stage C0-A Hypothesis Verdict

当前：

```text
H1_STATUS = PARTIALLY_SUPPORTED

H4_STATUS = PARTIALLY_SUPPORTED

H2_STATUS = NOT TESTED
H3_STATUS = NOT TESTED
```

H1：

```text
Personalized prompts exhibit task-dependent
KV retention / outcome topology.
```

支持来自：

```text
task-method-policy-budget region behavior不同
LaMP-3 region-quality association稳定
H2O / Streaming profile/history/current region coverage不同
```

不能升级 SUPPORTED，因为：

```text
position confounding
prompt-length confounding
LaMP-1 coarse-region association弱
```

H4：

```text
部分 compression failures
与 specific semantic-region loss 有 association。
```

只 PARTIAL，因为：

```text
LaMP-1 不支持统一 coarse-region story
H2O invalid strata 样本少
observational association != causal mechanism
```

---

# 11. Position Confounding

StreamingLLM position-retention Spearman：

```text
budget 96  = 0.739
budget 192 = 0.874
budget 384 = 0.847
```

因此：

```text
Streaming retains CURRENT_QUERY
```

不能解释为：

```text
Streaming understands query semantics.
```

更可能部分来自：

```text
CURRENT_QUERY 在 prompt tail
+
Streaming recency policy
```

必须持续区分：

```text
semantic importance
vs
positional consequence
```

---

# 12. H2O Profile Coverage

PAG 中：

```text
H2O - Streaming
profile-layout coverage advantage
≈ +0.1745
```

position-stratified 后仍保持正值：

```text
约 +0.2189 → +0.1153
```

正式 verdict：

```text
H2O_PROFILE_POSITION_VERDICT =
POSITION_PARTIALLY_EXPLAINS
```

所以可以说：

```text
H2O 对 PAG profile region 的高 coverage
不能完全由 profile position 解释。
```

但不能说：

```text
H2O understands personalization.
```

---

# 13. LaMP Task Functional Typology

目前不应该只用：

```text
classification
vs
generation
```

更合适的 functional types：

| Task | Functional Type | Personalization Utility |
|---|---|---|
| LaMP-1 | Candidate / Evidence Decision | localized topical evidence |
| LaMP-2 | Closed-label Classification | historical category preference + constraints |
| LaMP-3 | Preference Calibration | distributed rating-scale calibration |
| LaMP-5 | Content-conditioned Style Generation | title style / language / research-expression habit |
| LaMP-7 | Style Transfer / Paraphrasing | writing style / tone / lexical pattern |

最终方法禁止：

```python
if task == "LaMP-1":
    ...
```

理想方向应该由 semantic task signature 决定，例如：

```text
OUTPUT_SPACE
GENERATION_HORIZON
PERSONALIZATION_TARGET
EVIDENCE_LOCALITY
CONSTRAINT_FRAGILITY
```

---

# 14. Quest 的当前定位

参考核心思想：

```text
KV importance
不是固定属性，
而依赖当前 Query。
```

Quest-style：

```text
Query q
→ Key-page min/max metadata
→ page attention upper bound
→ Top-K relevant pages
```

但原 Quest 更接近：

```text
full KV retained
+
dynamic sparse page access
```

而本项目 baseline：

```text
fixed actual KV budget
+
permanent retention / eviction
```

因此本项目不能称：

```text
Quest reproduction
```

只能称：

```text
Quest-inspired
anchor-conditioned page criticality diagnostic
```

---

# 15. Stage C0-B Protocol v1.1

Parent protocol：

```text
a3f9d6c1fe827669e8321d00bcbfe891b9d23d6231945cdc1f71300e9aa49ab4
```

v1.1：

```text
bd6286ab38de29a6dc295502f3d8c2c72b2f14b277602f02bc
```

Frozen：

```text
B1_CONTEXT_COUNT = 50

B2_PREREGISTERED_CONTEXT_COUNT = 200

B1_MANIFEST_UNCHANGED = true
B2_MANIFEST_UNCHANGED = true
```

Selection：

```text
gold blind
prediction blind
metric blind
invalid blind
outcome blind
```

---

# 16. Q/K Diagnostic Contract

Primary：

```text
POST_ROPE_SHARED_GENERATION_BOUNDARY
```

Sensitivity：

```text
PRE_ROPE_POSITION_FREE
```

Anchor definitions：

```text
CURRENT_QUERY:
LaMP-1 exact CURRENT_QUERY
other tasks exact CURRENT_CONTENT

PROFILE:
exact USER_PROFILE
PAG only

HISTORY:
exact RETRIEVED_HISTORY

CONSTRAINT:
instruction
candidate / label
output constraint
kept separately
```

Primary anchor aggregation：

```text
MAX_OVER_ALL_EXACT_ANCHOR_TOKENS
```

Sensitivity：

```text
MEAN_OVER_ALL_EXACT_ANCHOR_TOKENS

MAX_OVER_MATCHED_ANCHOR_TOKEN_COUNT
```

Anchor-length controls were added specifically to prevent:

```text
long profile anchor
→ more max opportunities
→ artificial diffusion
```

---

# 17. Criticality Distribution

Primary transform：

```text
stable float32 softmax(
    U / sqrt(128)
)
```

Page sizes：

```text
Primary = 16
Sensitivity = 32, 64
```

Layer sensitivity：

```text
EARLY
MIDDLE
LATE
```

H2 endpoints：

```text
Top-10% Jaccard
Spearman rank correlation
```

H3 endpoints：

```text
normalized entropy
effective page fraction
```

---

# 18. Stage C0-B1：Job 5096

Job：

```text
5096
```

状态：

```text
COMPLETED
POST-RUN VALIDATION = PASS
```

Submission seal：

```text
19ca77f152d1c497994e8b7308ea41df4f30edc92e7a9765ccacc8ec7c4005da
```

完整性：

```text
B1_CONTEXT_COUNT = 50

HOOK_EQUIVALENCE_10_OF_10 = PASS

28-layer coverage = PASS
4-KV-group coverage = PASS

NPZ hashes 50/50 = PASS

finite masses = PASS
nonnegative masses = PASS
per-layer normalization = PASS

GENERATION = false
NEW_PREDICTIONS = false
GOLD_USED = false
```

---

# 19. B1 Primary Results

整体：

```text
Query-personalization Top-10% Jaccard
= 0.781

Query-personalization Spearman
= 0.904
```

Query distribution：

```text
normalized entropy
= 0.558

effective-page fraction
= 0.210
```

Personalization distribution：

```text
normalized entropy
= 0.593

effective-page fraction
= 0.234
```

因此：

```text
Query 与 Personalization rankings
不是完全相同，
但总体高度 aligned。
```

---

# 20. 思路收敛_0814 的第一处核心校正

旧表述：

```text
Query relevance
≠
Personalization relevance
```

作为 hypothesis 可以保留。

但作为 observation 必须改为：

```text
Query-conditioned relevance
and
personalization-conditioned relevance

are strongly aligned
but not fully interchangeable.
```

中文：

> 当前 Query 能解释 personalization-related context relevance 的很大一部分，但不能完整覆盖 personalization-specific information。

不能再构造：

```text
Query relevance
和
Persona relevance

完全分离
```

的叙事。

---

# 21. Profile vs Retrieved History：B1 最重要的新发现之一

Matched anchor-length control：

```text
Query ↔ Profile

Jaccard  = 0.664
Spearman = 0.831
```

而：

```text
Query ↔ History

Jaccard  = 0.796
Spearman = 0.905
```

即：

```text
Query–Profile divergence
>
Query–History divergence
```

这是当前比 generic：

```text
Query ≠ Personalization
```

更有价值的 observation。

解释：

```text
RAG history
本身由 current query retrieval 获得，
因此天然 query-aligned。

Profile
由更广泛 user history 聚合，
更可能表示 global preference / style，
因此包含更多 query-complementary information。
```

因此未来 Persona branch 必须拆分：

```text
Retrieved History Utility

Profile / Global Persona Utility
```

不得默认它们是同一种 personalization signal。

---

# 22. Shared Utility：对原 Budget Formula 的核心修正

《思路收敛_0814》原设计：

\[
B=B_{\text{core}}+B_{\text{evidence}}+B_{\text{personal}}
\]

隐含：

```text
Query budget
和
Persona budget

互相独立。
```

B1：

```text
Jaccard ≈ 0.781
```

说明两者存在大量 overlap。

因此更合理的预算约束：

\[
\left|
S_{\mathrm{core}}
\cup
S_q
\cup
S_p
\right|
\le B
\]

而不是简单：

\[
|S_{\mathrm{core}}|
+
|S_q|
+
|S_p|
=B
\]

定义：

\[
S_{\mathrm{shared}}
=
S_q\cap S_p
\]

\[
S_q^{+}
=
S_q-S_p
\]

\[
S_p^{+}
=
S_p-S_q
\]

未来方法结构更适合：

```text
Protected Core

+

Shared Query–Persona Utility

+

Query-specific Evidence Complement

+

Persona-specific Complement
```

这比：

```text
先分 Query budget
剩余全部给 Persona
```

更符合 B1 evidence。

---

# 23. Overlap 的地位必须提升

《思路收敛_0814》中：

```text
O_qp
```

最初只是用于：

```text
防止 Hq / Hp 相同但 ranking 不同
```

的辅助指标。

Job 5096 后，应提升为 Utility Topology 的核心变量。

因为：

```text
O_qp 高
→ Query-selected pages 已覆盖大量 Persona utility
→ 独立 Persona complement 较少

O_qp 低
→ Query policy 会漏掉大量 Persona-specific pages
→ 需要额外 Persona complement budget
```

因此：

\[
Topology=
(H_q,H_p,O_{qp})
\]

仍然合理，

但：

```text
O_qp
```

不再是 tie-breaker，

而是：

```text
shared utility
vs
complementary utility
```

的主要判别量之一。

---

# 24. Layer Dependence：新的重要维度

B1：

```text
EARLY
Jaccard  = 0.834
Spearman = 0.947

LATE
Jaccard  = 0.666
Spearman = 0.792
```

说明：

```text
Query–Persona relationship
具有显著 layer dependence。
```

早层：

```text
高度 aligned
```

晚层：

```text
明显更加 divergent
```

因此未来更精确的 topology 可能是：

\[
Topology^{(l)}
=
(H_q^{(l)},H_p^{(l)},O_{qp}^{(l)})
\]

但：

```text
DO NOT implement layer-specific algorithm yet.
```

必须先等 B2 confirmatory。

---

# 25. Pre-RoPE Sensitivity

B1：

```text
POST-RoPE primary
Jaccard  = 0.781
Spearman = 0.904

PRE-RoPE
Jaccard  = 0.616
Spearman = 0.873
```

去除 positional geometry 后：

```text
overlap 反而下降。
```

因此 B1 不支持：

```text
Query–Persona divergence
主要由 position / RoPE 产生
```

至少 discovery evidence 更符合：

```text
representation-level differences
本身已经存在。
```

但仍只能作为 mechanism signal，
不能解释成 causal personalization utility。

---

# 26. H2 当前状态

B1：

```text
B1_H2_MECHANISM_VERDICT =
SIGNAL_PRESENT
```

但正式：

```text
H2_STATUS =
NOT_TESTED_PENDING_B2_CONFIRMATORY_DIAGNOSTIC
```

H2 当前更严谨的 formulation：

> Current-query representations capture substantial personalized-context relevance, but may fail to recover a systematic query-complementary component, particularly for profile/global-persona information.

能够直接被 B1 支持的说法仅为：

```text
different semantic anchors
induce measurably different
page-criticality rankings
```

不能直接说：

```text
these pages have different
true causal personalization utility
```

---

# 27. H3：Concentration ↔ Coverage 的关键校正

《思路收敛_0814》原框架：

```text
Concentrated evidence
→ Top-K focus

Distributed personalization
→ Coverage retain
```

当前 B1：

```text
Query entropy

distributed = 0.570
localized   = 0.540
Δ ≈ 0.030

Personalization entropy

distributed = 0.598
localized   = 0.585
Δ ≈ 0.013
```

方向符合原 hypothesis：

```text
distributed tasks
略微更加 diffuse
```

但 effect 目前较小。

因此：

```text
Concentration ↔ Coverage
```

仍然是：

```text
candidate allocator hypothesis
```

而不是：

```text
confirmed routing rule
```

当前绝对禁止直接实现：

```python
if H > threshold:
    coverage()
else:
    topk()
```

B2 必须先确认 effect 是否稳定、足够大、不是 task/prompt-length artifact。

---

# 28. Utility Topology Estimator：保留，但重新定位

原定义：

\[
Topology=(H_q,H_p,O_{qp})
\]

目前仍然有价值。

Job 5096 已证明：

```text
Hq measurable
Hp measurable
Oqp measurable

query/persona distributions
not identical

layer dependence exists
```

因此：

```text
Utility Topology Estimator
```

作为：

```text
diagnostic abstraction
```

得到初步支持。

但当前不能直接：

```text
Topology
→ binary concentrated/distributed label
```

更合理的候选方向：

```text
continuous topology

→ shared/complementary structure

→ joint allocation
```

---

# 29. Facility-Location Coverage：当前不能视为已验证方法

《思路收敛_0814》提出：

\[
F(S)
=
\sum_{j\in P}
w_j
\max_{i\in S}
sim(e_j,e_i)
\]

用于 distributed persona coverage。

这一 formulation 可以作为 Stage C1 的候选机制。

但是 Job 5096 只验证：

```text
anchor-conditioned page criticality
ranking / entropy / overlap
```

没有验证：

```text
facility-location representation
能提高 generation fidelity。
```

因此：

```text
FACILITY_LOCATION =
CANDIDATE IMPLEMENTATION ONLY
```

不得写成：

```text
B1 proves coverage selection should use facility location.
```

---

# 30. Protected Core：目前仍建议保留

当前结构：

```text
Task Constraint
→ Protected Core
```

有部分 C0-A evidence 支持。

Protected candidates：

```text
instruction
candidate / label space
rating scale
output constraint
current-input minimum
```

尤其：

```text
LaMP-2
LaMP-3
```

已有 invalid-vs-valid association。

但 H4：

```text
PARTIALLY_SUPPORTED
```

因此 protected core 更适合解释成：

```text
minimum safety / task-fidelity reservation
```

而不是：

```text
所有 failure 的完整解释。
```

---

# 31. 当前推荐的方法概念图

旧版本：

```text
Current Query
→ Query Evidence

User Persona
→ Persona Utility

Task Constraint
→ Protected Core

→ Concentrated / Distributed
→ Top-K / Coverage
```

更新后：

```text
                     Personalized Prompt
                            │
       ┌────────────────────┼────────────────────┐
       ↓                    ↓                    ↓
 Current Query        Personalization      Task Constraint
       │                    │                    │
       │          ┌─────────┴─────────┐          │
       ↓          ↓                   ↓          ↓
 Query         Retrieved          Profile /   Protected
 Criticality   History Utility    Persona      Core
                                   Utility
       │          │                   │
       └──────────┴─────────┬─────────┘
                            ↓
                     Utility Topology

                   Hq / Hp / Oqp
                 + layer sensitivity
                            │
                            ↓
                  Shared vs Complementary
                       Utility Structure
                  ┌─────────┴─────────┐
                  ↓                   ↓
              Shared Utility       Complement
                                Query / Persona
                  └─────────┬─────────┘
                            ↓
                    Joint KV Allocation
                            │
                     Fixed KV Budget B
```

暂时不要在主图中把：

```text
Concentrated
→ Top-K

Distributed
→ Facility Location
```

写成已确定 branch。

可保留为：

```text
Stage C1 candidate allocator
pending B2 H3 verdict
```

---

# 32. 当前最可能的科学 contribution

如果 B2 支持 B1，最有潜力的 contribution 不再是：

```text
“Personalized AI 需要一个 Query-aware KV method”
```

因为这一点过于接近 Quest。

也不是：

```text
“不同 task 使用不同 KV policy”
```

因为 task-aware KV 已有大量相关工作。

更有潜力的是：

> Personalized context contains a large shared query-personalization utility component together with a systematic query-complementary personalization component. The size and structure of this complement depend on personalization representation and model depth.

对应方法问题：

> Under a fixed KV budget, how should a model preserve protected task constraints, shared query-persona utility, and the marginal query/persona complements without redundantly allocating memory to highly overlapping context pages?

这是目前比：

```text
Query relevance != personalization relevance
```

更加符合 B1 evidence 的 formulation。

---

# 33. H1–H4 当前状态

```text
H1 —
Personalized prompts exhibit
task-dependent KV utility distributions.

STATUS = PARTIALLY_SUPPORTED
```

---

```text
H2 —
Current-query relevance is insufficient
to fully characterize personalization-conditioned relevance.

B1_MECHANISM = SIGNAL_PRESENT

FORMAL_STATUS =
NOT_TESTED_PENDING_B2
```

---

```text
H3 —
Localized evidence tasks favor concentration,
while distributed personalization tasks require coverage.

B1_MECHANISM = SIGNAL_PRESENT_BUT_MODEST

FORMAL_STATUS =
NOT_TESTED_PENDING_B2
```

---

```text
H4 —
A subset of compression failures is associated
with loss of task-critical semantic regions.

STATUS =
PARTIALLY_SUPPORTED
```

---

# 34. Stage C0-B1 Artifact Paths

B1 analysis：

```text
/home/xiaopli2/rzh/model_lamp/outputs/
stage_c0_b_b1_analysis_20260815_064627/
```

关键：

```text
reports/stage_c0_b_b1_analysis.md
tables/h2_primary_context.csv
b1_discovery_status.json
```

文档：

```text
/home/xiaopli2/rzh/model_lamp/docs/stage_c/
stage_c0_b_b1_results.md
```

Job 5096 submission seal：

```text
19ca77f152d1c497994e8b7308ea41df4f30edc92e7a9765ccacc8ec7c4005da
```

---

# 35. Baseline Full-Data Chain 状态

Stage B full-data design：

```text
5 tasks
× 4 methods
× strict / Streaming384 / H2O384

FULL_LOGICAL_UNIT_COUNT = 40,208
EXPECTED_TOTAL_RECORDS = 120,624
PLANNED_SHARD_COUNT = 57
```

《思路收敛_0814》最近记录：

```text
42 / 57 shards complete / progressed
```

但这是 2026-08-14 文档状态。

因此 2026-08-15 新窗口必须：

```text
read-only verify current live chain state
```

不能假设：

```text
42/57
```

仍然是最新值。

直到：

```text
57/57 complete
120,624 records closed
validator PASS
final seal complete
```

必须保持：

```text
BASELINE_FULL_DATA_RESULTS_COMPLETE = false
FINAL_BASELINE_TABLE = NOT READY
```

不得使用 partial full-data results 修改 Stage C hypothesis 或 B2 sampling。

---

# 36. Baseline Full-Data 与 Stage C 的关系

两条链并行：

```text
Baseline confirmatory execution
          │
          └── full 120,624-run closure

Stage C mechanism research
          │
          └── B2 → Stage C1
```

原则：

```text
baseline full-data
不阻塞 Stage C hypothesis testing
```

但：

```text
partial baseline results
不能反馈修改 Stage C protocol。
```

Baseline 一旦全部封存，可用于最终 paper comparator 和 external confirmation。

---

# 37. 下一步：Stage C0-B2

当前唯一主要 method-research action：

```text
STAGE_C0_B_GPU_B2
```

已经预注册：

```text
5 tasks
× 2 methods
× 20 contexts

= 200 contexts
```

Methods：

```text
rag
proper_style_pag
```

Selection：

```text
frozen before B1 outcome
gold blind
prediction blind
metric blind
invalid blind
outcome blind
```

不得修改 B2 sample IDs。

---

# 38. B2 的四个首要问题

## Q1. Query–Profile divergence 是否 confirm？

重点检验：

```text
Query ↔ Profile

vs

Query ↔ Retrieved History
```

B1：

```text
Profile divergence > History divergence
```

如果 B2 confirm：

这可能成为 H2 最核心 observation。

---

## Q2. Layer dependence 是否 confirm？

B1：

```text
early:
0.834 / 0.947

late:
0.666 / 0.792
```

如果 B2 confirm：

说明：

```text
personalization-specific complement
可能在 late representations 中更加明显。
```

但在 confirm 前：

```text
DO NOT implement layer-specific policy.
```

---

## Q3. Pre-RoPE divergence 是否 confirm？

B1：

```text
POST Jaccard = 0.781
PRE  Jaccard = 0.616
```

如果 B2 继续：

```text
PRE divergence > POST divergence
```

则 signal 不容易用 positional geometry 完全解释。

---

## Q4. H3 effect size 是否足够？

B1：

```text
entropy difference only ~0.01–0.03
```

如果 B2 仍然很小：

```text
ABANDON hard binary
Concentration ↔ Coverage routing
```

转向：

```text
continuous joint utility allocation
```

如果 B2 显示稳定、显著、更细粒度的 topology separation：

再考虑：

```text
adaptive concentration/coverage allocator
```

---

# 39. B2 Formal Verdict Rules

B1 只能：

```text
SIGNAL_PRESENT
```

B2 才允许：

```text
H2 =
SUPPORTED
PARTIALLY_SUPPORTED
NOT_SUPPORTED

H3 =
SUPPORTED
PARTIALLY_SUPPORTED
NOT_SUPPORTED
```

不要把：

```text
statistical difference
```

自动等于：

```text
causal personalization utility
```

最强允许 claim：

> current-query representations do not completely reproduce the page-criticality rankings induced by personalization-region representations.

进一步 causal claim 必须依赖 later controlled retention intervention。

---

# 40. B2 后的决策树

```text
                     B2 complete
                          │
             ┌────────────┴────────────┐
             ↓                         ↓
         H2 survives               H2 fails
             │                         │
             │                     reconsider
             │                  persona-specific
             │                     mechanism
             ↓
      Does H3 survive?
        │           │
       YES          NO
        │           │
        ↓           ↓
Topology-aware    Shared +
Concentration/    Complementary
Coverage          Joint Allocation
Allocator         without hard routing
        │           │
        └─────┬─────┘
              ↓
        Stage C1 Method Design
```

如果 H2 与 H3 都不支持：

```text
NO-GO
```

不得为了继续项目强行设计方法。

---

# 41. Stage C1 当前禁止提前实现

当前：

```text
STAGE_C1_METHOD_DESIGN = NOT_STARTED
```

在 B2 formal verdict 前禁止：

```text
new KV candidate implementation

hard-coded task router

learned allocator

facility-location production policy

layer-specific method

full generation pilot

50-sample new-method pilot

full-universe innovation run
```

---

# 42. 如果进入 Stage C1，目前优先的方法形式

仅作为 provisional direction：

```text
Protected Core

+

Shared Query–Persona Utility

+

Query-specific Marginal Utility

+

Persona-specific Marginal Utility

under

|S_core ∪ S_q ∪ S_p| ≤ B
```

相较旧方案：

```text
B_core + B_query + B_persona
```

该 formulation：

1. 显式利用 query/persona overlap；
2. 避免 duplicated budget；
3. 可以自然处理 profile 比 history 更大的 complement；
4. 不要求强制 binary topology；
5. 可以以后再加入 layer-aware information；
6. 与 Quest single-query Top-K 有明确差异。

---

# 43. 当前 Novelty Boundary

不要把以下任何一个单独称为主要 novelty：

```text
task-aware KV
region-aware KV
query-aware KV
multi-query KV
Top-K query retrieval
```

当前潜在 novelty 应集中于：

```text
personalized context
内部存在：

shared query-persona utility
+
query-complementary persona utility

且这种 complement
与 personalization representation
和 model depth 相关。
```

真正的方法 contribution 应解决：

```text
如何在 fixed KV budget 中
无重复地联合保留这些 utility components。
```

---

# 44. 当前 Scientific Interpretation Boundary

允许：

> Query and personalization anchor rankings are strongly aligned but measurably non-identical.

允许：

> Query-profile divergence is larger than query-history divergence in B1.

允许：

> Late layers exhibit larger query-personalization divergence than early layers in B1.

允许：

> Distributed tasks show modestly higher criticality entropy in B1.

禁止：

> Query relevance and true personalization utility are proven to be different causal variables.

禁止：

> Personalized tasks require distributed coverage.

禁止：

> Facility-location coverage is already validated.

禁止：

> Late layers contain personalization information.

禁止：

> H2/H3 are supported before B2.

---

# 45. Baseline Read-Only Boundary

必须继续保持只读：

```text
prompt baseline v2
formal 3500-run pilot
Stage A artifacts
parser-v1
parser-v2
Stage B protocol
Stage B2C registry
Stage B1R artifacts
Job 4967 records
corrected Stage B3 validator
Stage B4 manifests/seals
C0-A artifacts
C0-B v1.1 protocol
B1/B2 preregistered manifests
Job 5096 outputs
```

Stage C 新代码只能 additive：

```text
src/kv_innovation/
scripts/stage_c/
tests/kv_innovation/
docs/stage_c/
outputs/stage_c*/
```

---

# 46. 新窗口建议第一轮动作

新的 GPT/Codex 窗口不要重新从 baseline 开始讨论。

第一轮应：

```text
1. 完整阅读本 snapshot

2. 只读确认：
   - C0-B v1.1 protocol hash
   - B2 preregistered manifest
   - Job 5096 validation
   - Stage B4 live status

3. 不修改 B2 sample selection

4. 对 B1 report 做一次 read-only consistency review

5. 准备 Stage C0-B2 200-context confirmatory submission protocol

6. 用户授权后提交 B2

7. B2 完成后先做 formal H2/H3 analysis

8. 再决定 Stage C1
```

---

# 47. 不应再做的事情

不要：

```text
继续优化 B1 指标

根据 B1 挑新的 B2 样本

为了更漂亮的 H3 修改 task family

根据 B1 调 entropy threshold

提前设计 top-K/coverage threshold

把 profile/history 合并成单一 persona signal

回写 baseline

使用 Stage B4 partial performance 调 Stage C hypothesis

直接跑 new method generation
```

---

# 48. 当前最核心的研究问题

2026-08-15 版本：

> Personalized context is neither completely query-independent nor fully reducible to current-query relevance. A large fraction of KV utility is shared between query and personalization signals, while profile-based personalization appears to contain a larger query-complementary component than retrieved history. Under a fixed KV budget, can we exploit this shared/complementary utility structure to preserve task fidelity and personalized behavior more effectively than task-agnostic KV eviction or single-query selection?

中文：

> Personalized Prompt 中的 KV utility 并不是“Query 与 Persona 两套完全独立的重要性”，而更像“一个高度重叠的 shared utility + 一部分 query/persona-specific complement”。其中 profile 相比 retrieved history 显示出更大的 query-complementary component。核心问题因此变成：在固定 KV budget 下，能否利用这种 shared/complementary utility topology，在避免重复预算的同时保留任务约束、当前 evidence 和 personalization-specific information？

这是当前 Stage C 最推荐的主研究问题。

---

# 49. 新窗口快速交接摘要

可直接复制给新窗口：

> 项目已经完成 Prompt Personalized baseline、StreamingLLM/H2O strict-KV reproduction、3,500-run formal pilot、Stage A/B baseline artifact freeze，以及 Stage C0-A semantic-region evidence mining。C0-A 得到 H1/H4 PARTIALLY_SUPPORTED，并发现 coarse region retention 无法统一解释 failure：LaMP-3 更像 region/constraint coverage failure，LaMP-1 更像 within-history evidence-selection failure，LaMP-7 PAG 还存在 decode-only temporal erosion。随后冻结 Quest-inspired C0-B v1.1 Q/K diagnostic protocol。Job 5096 已完成 50-context B1，50/50 contexts、10/10 hook equivalence、28-layer/4-KV-group validation 全部 PASS，无 generation、无 gold。B1 的 Query–Personalization Top-10% Jaccard=0.781、Spearman=0.904，说明两者高度 aligned 但不完全相同；matched-length 下 Query–Profile 为 0.664/0.831，Query–History 为 0.796/0.905，说明 profile 具有更大的 query-complementary signal。差异具有 layer/representation sensitivity：early=0.834/0.947，late=0.666/0.792，pre-RoPE=0.616/0.873。H3 的 distributed-vs-localized entropy difference 仅约 0.01–0.03，因此 Concentration→Top-K / Distributed→Coverage 只能保留为候选 hypothesis，不能进入方法实现。旧 `B=B_core+B_query+B_persona` 也应修正为 set-union/shared-complement formulation：`|S_core ∪ S_q ∪ S_p|≤B`。当前 H2/H3 正式状态仍是 NOT_TESTED_PENDING_B2；下一步是已经 preregistered 的 200-context C0-B2 confirmatory diagnostic，B2 前不得进入 Stage C1。

---

# 50. 最终状态标签

```text
PROJECT_PHASE =
STAGE_C_METHOD_INNOVATION

BASELINE_REPRODUCTION =
FROZEN / CONFIRMATORY_FULL_DATA_STILL_RUNNING_OR_PENDING_CLOSURE

BASELINE_FULL_DATA_RESULTS_COMPLETE =
false

STAGE_C0_A =
COMPLETE

H1 =
PARTIALLY_SUPPORTED

H4 =
PARTIALLY_SUPPORTED

STAGE_C0_A1 =
COMPLETE

STAGE_C0_B_PROTOCOL_VERSION =
v1.1

STAGE_C0_B_PROTOCOL_SHA256 =
bd6286ab38de29a6dc7bed7591eccd6c295502f3d8c2c72b2f14b277602f02bc

STAGE_C0_B_GPU_B1 =
COMPLETE_AND_VALIDATED

B1_SLURM_JOB_ID =
5096

B1_SUBMISSION_SEAL =
19ca77f152d1c497994e8b7308ea41df4f30edc92e7a9765ccacc8ec7c4005da

B1_H2_MECHANISM_VERDICT =
SIGNAL_PRESENT

B1_H3_MECHANISM_VERDICT =
SIGNAL_PRESENT_BUT_MODEST

H2_FORMAL_STATUS =
NOT_TESTED_PENDING_B2

H3_FORMAL_STATUS =
NOT_TESTED_PENDING_B2

B2_PREREGISTERED_CONTEXT_COUNT =
200

STAGE_C0_B_GPU_B2 =
NOT_STARTED

STAGE_C1_METHOD_DESIGN =
NOT_STARTED

CURRENT_METHOD_DIRECTION =
SHARED_AND_COMPLEMENTARY_PERSONALIZATION_UTILITY_AWARE_KV_ALLOCATION

HARD_CONCENTRATION_COVERAGE_ROUTING =
NOT_YET_SUPPORTED

BASELINE =
READ_ONLY

NEXT_RESEARCH_ACTION =
RUN_AND_ANALYZE_PREREGISTERED_STAGE_C0_B2_BEFORE_METHOD_DESIGN
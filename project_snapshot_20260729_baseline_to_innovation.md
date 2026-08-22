# Project Snapshot：LaMP Personalized Prompt Baselines、Strict KV Reproduction 与方法创新阶段交接

更新时间：2026-07-29 17:11（UTC+8）  
项目路径：`/home/xiaopli2/rzh/model_lamp/`  
当前基准 Git commit：`e0795fed46cac265f85b2fc21ab10f3311723ed7`  
整合来源：`project_snapshot_20260707.md`、`project_snapshot_20260714.md`、`project_snapshot_20260721.md`、`project_snapshot_20260724.md`、`project_snapshot_20260728.md`，以及 2026-07-29 当前窗口完成的 Stage B.3/B.4 工作。  
用途：供新的 GPT / Codex 窗口快速恢复项目全链路，并将工作重心从 baseline reproduction 转入 method innovation。

> 本文是科研交接快照，不是自动执行 Prompt。新的创新窗口应先理解冻结基线，再设计创新方法；不得为了新方法回写、覆盖或改变 baseline 的科学口径。

---

## 0. 一句话结论

项目已经完成两类核心 baseline 的复现、校验和冻结：

1. **PROPER-style prompt-based personalization baseline**：`no_profile / icl_recent / rag / majority_profile_pag / proper_style_pag × full_kv`；
2. **Strict KV robustness baseline**：`strict-full / StreamingLLM-384 / H2O-384`，其中 StreamingLLM 与 H2O 均为面向 Qwen2.5 RoPE/GQA 的 correctness-oriented adaptation，而不是 paper-exact serving implementation。

截至当前：

```text
PROMPT_BASELINE_V2_FROZEN
STRICT_KV_ALGORITHMIC_REPRODUCTION_VALIDATED
FORMAL_3500_RUN_PILOT_COMPLETE
STAGE_A_COMPLETE
STAGE_B_PROTOCOL_FROZEN
FULL_PROFILE_LAYER_SEALED
FULL_UNIVERSE_ARTIFACT_LAYER_SEALED
STAGE_B3_ACCEPTED_AFTER_VALIDATOR_CORRECTION
STAGE_B4_FULL_DATA_SUBMISSION_AUDIT_PASS
READY_FOR_FULL_DATA_SUBMISSION = true
STRICT_REPRODUCTION_READY = false
FINAL_PAPER_TABLE = not ready
```

从科研工作性质看，**baseline reproduction 主体已经告一段落**。后续应在新的窗口中独立开展方法创新研究；与此同时，full-data confirmatory run 作为冻结基线的规模化确认实验继续执行或等待验收，不应阻塞创新方案设计。

---

## 1. 项目研究问题与两条主线

### 1.1 Prompt personalization baseline 主线

研究不同个性化上下文构造方式对 LaMP 任务质量的影响：

```text
Local LaMP sample
→ task/data schema audit
→ task-specific prompt semantics
→ personalization method
   ├── no_profile
   ├── icl_recent
   ├── rag
   ├── majority_profile_pag
   └── proper_style_pag
→ Qwen2.5-7B-Instruct
→ full-KV generation
→ task-specific evaluation
```

### 1.2 Strict KV robustness baseline 主线

研究在相同个性化 prompt 下，KV retention policy 相对于 paired strict-full reference 的质量变化：

```text
sealed dependency/prompt/token artifact
→ identical token IDs and generation config
→ tokenwise strict generation backend
   ├── full_kv_strict_backend
   ├── streamingllm_strict_candidate @ 384
   └── h2o_strict_candidate @ 384
→ generation records + KV telemetry
→ parser-v1 primary evaluation
→ ALL / ACTUALLY_COMPRESSED / NO_COMPRESSION reporting
```

当前基线研究已经证明：

```text
KV compression 的影响并非单一“压缩率—性能”关系，
而是存在 task × prompt method × KV policy 的交互。
```

这正是下一阶段方法创新的科学入口。

---

## 2. 冻结的任务范围与任务语义

### 2.1 Full-data strict-KV primary tasks

```text
LaMP-1
LaMP-2
LaMP-3
LaMP-5
LaMP-7
```

### 2.2 LaMP-4

```text
LaMP-4 = EXCLUDED_PENDING_STRICT_PILOT
```

LaMP-4 已包含在旧 500-sample full-KV prompt baseline 中，但没有进入 strict-KV formal pilot，因此不得静默加入当前 strict-KV full-data 主实验。

### 2.3 LaMP-1

任务：citation identification。

要求：

- current query 提供候选 citation labels；
- 模型仅输出当前 candidate label；
- 用户历史可以包含论文标题、摘要、元数据和研究兴趣；
- 禁止伪造历史 citation decision；
- 禁止历史 gold label 泄漏。

### 2.4 LaMP-2

本地任务是：

```text
Local Article/News Category Classification
```

不是 PROPER 中的 LaMP-2M movie tagging。因而：

- 本地绝对分数不能与 LaMP-2M 直接比较；
- 非法 label 保持 invalid；
- 不得将非法输出映射成“最接近”的合法标签。

### 2.5 LaMP-3

任务：1–5 rating prediction。  
Primary metric：MAE，越低越好。

禁止：

- clamp；
- round；
- 把非法输出映射到 1–5；
- 将 accuracy 作为主指标替代 MAE。

### 2.6 LaMP-5

当前冻结的开放式生成任务。  
Primary metric：ROUGE-L。

### 2.7 LaMP-7

任务：tweet paraphrasing。  
不得回退为 next-tweet generation。

---

## 3. 冻结的 Prompt 方法定义

### 3.1 no_profile

仅包含当前任务输入与指令：

```text
history = none
profile = none
retrieval = none
```

作为非个性化 control。

### 3.2 icl_recent

使用冻结的最近用户历史作为 in-context examples。

### 3.3 rag

使用 query-relevant retrieved history，不生成用户 profile。

### 3.4 majority_profile_pag

旧的弱 profile-prior baseline。

特点：

- 轻量 profile；
- 在 LaMP-2 中通常接近 majority-label prior；
- 仅作为弱 profile-based ablation；
- 不能称为 faithful PROPER-style PAG。

### 3.5 proper_style_pag

定义：

```text
rich Qwen-generated user profile
+ frozen top-1 BM25 retrieved history
+ current task input/instruction
```

Profile generator：

```text
/home/xiaopli2/models/Qwen2.5-7B-Instruct
temperature = 0
```

它是对 PROPER Appendix / Tan-style PAG 的本地近似，不是 paper-exact realization。

### 3.6 Full-data 主实验方法集合

```text
no_profile
icl_recent
rag
proper_style_pag
```

`majority_profile_pag` 保留在 500-sample prompt baseline v2 中作为弱消融，但没有自动扩展到 strict-KV full-data universe。

---

## 4. Prompt baseline reproduction 的完成情况

### 4.1 数据审计与 safeguard

已完成：

- Local LaMP schema audit；
- task-specific prompt template audit；
- metric mapping audit；
- LaMP-1 history formatting safeguard；
- LaMP-2 local variant identification；
- LaMP-3 lower-is-better metric direction correction；
- LaMP-7 paraphrasing semantics correction。

LaMP-1 safeguard 结论：

```text
fake historical citation decisions = 0
gold leakage = 0
```

### 4.2 500-sample full-KV baseline v2

Output root：

```text
/home/xiaopli2/rzh/model_lamp/outputs/
proper_prompt_baselines_fullkv_main_v2_202607101101/
```

Slurm Job：`4405`  
状态：`COMPLETED / 0:0`  
规模：

```text
6 tasks × 5 prompt methods × 500 samples
30/30 task-method cells completed
```

冻结结果：

| Task / metric | no_profile | icl_recent | rag | majority_profile_pag | proper_style_pag |
|---|---:|---:|---:|---:|---:|
| LaMP-1 Accuracy ↑ | 0.4440 | 0.2160 | 0.5100 | 0.3500 | 0.5440 |
| LaMP-2 Accuracy ↑ | 0.5720 | 0.6660 | 0.7460 | 0.7340 | 0.7560 |
| LaMP-3 MAE ↓ | 0.4640 | 0.4320 | 0.2560 | 0.2980 | 0.2960 |
| LaMP-4 ROUGE-L ↑ | 0.1119 | 0.1174 | 0.1182 | 0.1211 | 0.1092 |
| LaMP-5 ROUGE-L ↑ | 0.3672 | 0.3874 | 0.4000 | 0.4042 | 0.4279 |
| LaMP-7 ROUGE-L ↑ | 0.3910 | 0.4011 | 0.4024 | 0.4098 | 0.3743 |

解释边界：

- 这是 prompt-method baseline 与 frozen SDPA anchor；
- 不是后续 strict-KV compression delta 的直接 paired reference；
- strict-KV full-data 阶段必须为每个 logical unit 新生成 strict-full reference。

---

## 5. 旧 approximate KV baselines 的最终定位

### 5.1 streamingllm_approx

旧 Hugging Face KV gather/pruning 近似：sink + recent。

最终定位：

```text
historical approximate stress baseline only
not strict StreamingLLM
```

### 5.2 h2o_shared

旧实现存在：

- shared keep indices；
- SDPA attention statistics 不可靠；
- eager backend 与 frozen SDPA full 不对齐；
- 长 prompt attention matrix OOM；
- zero-score tie degeneration。

最终定位：

```text
invalid for strict H2O claims
rejected from paper-facing strict results
```

### 5.3 window_kv

不进入当前论文主叙事，除非后续研究问题明确改变。

---

## 6. Strict KV reproduction 的完成情况

### 6.1 Strict backend

建立了统一 tokenwise generation backend，使以下方法共享相同 generation path：

```text
full_kv_strict_backend
streamingllm_strict_candidate
h2o_strict_candidate
```

### 6.2 StreamingLLM verdict

Registry name：

```text
streamingllm_strict_candidate
```

建议学术表述：

```text
StreamingLLM reproduction adapted to Qwen2.5 RoPE/GQA
using a correctness-oriented backend
```

Audit verdict：

```text
STRICT_ALGORITHMIC_REPRODUCTION_WITH_QWEN_ADAPTATION
```

不能声称：

- paper-exact implementation；
- latency speedup；
- throughput gain；
- optimized serving kernel。

### 6.3 H2O verdict

Registry name：

```text
h2o_strict_candidate
```

必须配置：

```text
prefill_mode = paper_style_full_prompt
```

建议学术表述：

```text
H2O with paper-style full-prompt initialization
and Qwen GQA mean aggregation
```

Audit verdict：

```text
STRICT_ALGORITHMIC_REPRODUCTION_WITH_QWEN_ADAPTATION
```

不是 PAPER_EXACT，主要因为：

- Qwen GQA mean aggregation；
- batch size 1；
- tokenwise correctness backend；
- 无 beam；
- 无优化 serving kernel。

### 6.4 Shared prefill

全局冻结：

```text
shared_prefill = off
```

只允许共享 CPU-side immutable tokenization/metadata，不共享未经 exact A/B 验证的 GPU prefill KV state。

---

## 7. Formal 3,500-run pilot 与 Stage A

### 7.1 Formal pilot

Root：

```text
/home/xiaopli2/rzh/model_lamp/outputs/
strict_kv_method_specific_pilot_50sample_dual_gpu_20260722164046/
```

矩阵：

```text
5 tasks
× 2 methods（rag, proper_style_pag）
× 50 samples
× 7 conditions
= 3,500 runs
```

每个 prompt context：

```text
1 strict-full
3 StreamingLLM：96 / 192 / 384
3 H2O：96 / 192 / 384
```

完整性：

```text
3500/3500 canonical records
3500 unique canonical keys
70/70 aggregate cells
10/10 shards PASS
fallback = 0
parser_error = 0
KV invariant violation = 0
```

### 7.2 384-budget pilot 结论

384 并非所有任务都无损，也不能概括为“压缩普遍提升”。主要结论：

- H2O 在多数场景中比 StreamingLLM 更接近 strict-full；
- 仍存在 task、prompt method 和 policy 的交互；
- LaMP-5/7 等生成任务仍有局部退化；
- 个别正 delta 可能来自确定性生成路径下的样本级分歧，不应解释为压缩天然提升质量。

### 7.3 Stage A

Root：

```text
/home/xiaopli2/rzh/model_lamp/outputs/
strict_kv_method_specific_pilot_50sample_dual_gpu_20260722164046/
stage_a_pilot_seal_20260724082727/
```

完成：

- parser-v1 global aggregation；
- parser-v1 artifact seal；
- 207 invalid 的 gold-blind audit；
- parser-v2 deterministic offline reparse；
- retention/compression telemetry analysis。

207 invalid 分类：

```text
EMPTY_OR_NONANSWER = 160
OUT_OF_LABEL_SPACE = 30
SEMANTIC_PARAPHRASE_ONLY = 16
AMBIGUOUS_MULTIPLE_LEGAL_OUTPUTS = 1
conservative parser-v2 recoverable = 0
```

结论：

```text
invalid 不是简单 parser wrapper 问题，
而是模型在压缩条件下真实产生的空答案、非法答案或不确定输出。
```

Parser 冻结状态：

```text
parser_v1 = primary
parser_v2 = offline-only sensitivity
```

禁止继续“修复”这 207 条 invalid，禁止用 gold 或 sibling prediction 纠正。

### 7.4 384 的真实压缩解释

Formal pilot：

```text
actually compressed = 386/500 = 77.2%
no compression = 114/500 = 22.8%
```

因此 384 被定义为：

```text
PRIMARY_HIGH_RETENTION_OPERATING_POINT
```

正式报告必须同时给出：

```text
ALL_RECORDS
ACTUALLY_COMPRESSED
NO_COMPRESSION
```

---

## 8. Stage B：全量 protocol 与 artifact layer

### 8.1 Protocol freeze

Root：

```text
/home/xiaopli2/rzh/model_lamp/outputs/
stage_b_protocol_freeze_20260724101955/
```

冻结：

```text
primary tasks = LaMP-1/2/3/5/7
primary methods = no_profile/icl_recent/rag/proper_style_pag
primary KV budget = 384
paired strict-full = required
shared_prefill = off
```

### 8.2 Profile generation

需要唯一 profile：

```text
10,052
```

已有 legacy profiles：`2,500`  
新生成：`7,552`

Smoke Job：`4878`，25/25 VALID。  
Full generation Job：`4883`，7,552/7,552，0 missing，0 failed。

Stage B.2C acceptance root：

```text
/home/xiaopli2/rzh/model_lamp/outputs/
stage_b2c_profile_acceptance_seal_20260727072916/
```

Unified registry：

```text
LEGACY_PROFILE_COUNT=2,500
NEW_PROFILE_COUNT=7,552
UNIFIED_PROFILE_REGISTRY_COUNT=10,052
DUPLICATE_KEY_COUNT=0
```

### 8.3 Full-universe materialization

Root：

```text
/home/xiaopli2/rzh/model_lamp/outputs/
stage_b1r_full_universe_artifact_materialization_20260728032254/
```

完成：

```text
eligible samples = 10,052
dependency artifacts = 40,208
prompt artifacts = 40,208
token artifacts = 40,208
logical units = 40,208
planned execution records = 120,624
```

每个 logical unit：

```text
(task, method, sample_id)
```

绑定唯一：

- dependency artifact；
- prompt artifact；
- token IDs；
- generation config；
- gold reference；
- parser/metric identity。

旧 500 输入回归：

```text
DEPENDENCY_REGRESSION = PASS
PROMPT_REGRESSION = PASS
TOKEN_REGRESSION = PASS
GENERATION_CONFIG_REGRESSION = PASS
UNEXPLAINED_MISMATCH_COUNT = 0
```

真实 prompt token 分布：

```text
min = 51
p50 = 496
p95 = 1,588
max = 6,971
<=384 = 16,231
>384 = 23,977
```

`>384` 只是 expected compression proxy，不等同于 runtime actual compression。

---

## 9. Stage B.3：Full-data GPU preflight

### 9.1 Sealed preflight matrix correction

真实 sealed matrix：

```text
60 logical units × 3 KV conditions = 180 records
```

不是旧 snapshot 中误写的：

```text
180 logical units / 540 records
```

### 9.2 Job 4967

```text
SLURM_JOB_ID=4967
STATUS=COMPLETED
EXIT_CODE=0:0
ELAPSED=00:47:09
GPU=2
CPU=8
MEMORY=128G
MAX_RSS_KB=4,654,040
```

Runtime seal：

```text
PASS
SHA256=b2586069a7c33af9df98bedb80eaa734817748a2cf543479b3edf4fad7eab193
```

完整性：

```text
180/180 records
60 strict-full
60 StreamingLLM
60 H2O
2 workers × 90 records
0 failure
0 duplicate
0 fallback
0 parser execution error
0 paired contract mismatch
```

Telemetry：

```text
StreamingLLM actually compressed = 34
StreamingLLM no compression = 26
H2O actually compressed = 34
H2O no compression = 26
```

### 9.3 Validator correction

原 validator 错误地对所有 H2O records 无条件要求：

```text
heavy_selection_not_zero_tie = true
```

但该 invariant 只在 `compression_triggered=true` 时有意义。

Corrected validator：

```text
name = stage_b3_postrun_validator_v2_no_compression_aware
version = 2
path = /home/xiaopli2/rzh/model_lamp/src/stage_b3/postrun_validator_v2.py
SHA256 = 5b371d89c9b5f81e15b8cfd2b35259d225d38dd93ecd09bf4736811d201ea1d9
```

新语义：

```text
compression_triggered=true
→ heavy_selection_not_zero_tie 必须为 true

compression_triggered=false
→ 不强制 heavy guard
→ 但 score/cache/prefill/budget/shared-prefill 等检查仍必须通过

telemetry 缺失、非布尔或自相矛盾
→ fail closed
```

### 9.4 Read-only revalidation

Correction root：

```text
/home/xiaopli2/rzh/model_lamp/outputs/
stage_b3_job4967_validator_correction_20260729115616/
```

结果：

```text
STAGE_B3_CORRECTION_STATUS=COMPLETE
STAGE_B3_ACCEPTANCE_STATUS=ACCEPTED_AFTER_VALIDATOR_CORRECTION
GPU_RERUN_REQUIRED=false
```

Acceptance seal：

```text
38c82bbd9fd04859cfae2808db69a35cb9128c2480a505e808952424fb2c4091
```

关键统计：

```text
H2O heavy guard false among compressed = 0
H2O heavy guard false among no-compression = 15
corrected H2O invariant failures = 0
parsed_but_invalid_prediction = 9
```

9 条 parsed-but-invalid 是模型质量结果，不是基础设施失败，未被修正。

---

## 10. Workload calibration

Job 4967 实测 policy runtime：

```text
strict-full mean / p95 = 20.87s / 47.72s
StreamingLLM mean / p95 = 32.00s / 75.09s
H2O mean / p95 / max = 34.60s / 90.98s / 98.08s
```

LaMP-5 是最慢 task family；H2O 长尾最高。

旧估算：

```text
3013.3411 GPU-hours
189 shards
```

校准后：

```text
central GPU-hours = 1056.567821
conservative GPU-hours = 1151.221407
high-tail GPU-hours = 1345.775504
planned shards = 57
max estimated shard hours = 11.807698
```

Shard 约束：

```text
one logical unit = indivisible execution group
1 strict-full + 1 StreamingLLM + 1 H2O
2 GPUs per Slurm task
2 independent workers
array concurrency = 1
Slurm time limit = 16:00:00
```

---

## 11. Stage B.4：Full-data submission audit

Audit root：

```text
/home/xiaopli2/rzh/model_lamp/outputs/
stage_b4_full_data_submission_audit_20260729152143/
```

Prepared full-data root：

```text
/home/xiaopli2/rzh/model_lamp/outputs/
stage_b4_full_data_strict_kv_20260729152143/
```

结果：

```text
STAGE_B4_AUDIT_STATUS=PASS
READY_FOR_FULL_DATA_SUBMISSION=true
FROZEN_FILES_MODIFIED=false
CPU_TESTS_PASS=61
CPU_TESTS_FAIL=0
CPU_TESTS_BLOCKED=0
DRY_RUN_STATUS=PASS
```

闭合性：

```text
FULL_SAMPLE_COUNT=10,052
FULL_LOGICAL_UNIT_COUNT=40,208
STRICT_FULL=40,208
STREAMINGLLM=40,208
H2O=40,208
EXPECTED_TOTAL_RECORDS=120,624
PLANNED_SHARD_COUNT=57
ARRAY_SPEC=0-56%1
```

Submission seal：

```text
655dd8996c675dc0d7502150afc353da92deed6d636dca0e67a8b9394517211d
```

Shard plan SHA-256：

```text
912c35112d8b84775412247b1577e00935c6dbe9441e13eaa84b3ab5f2bf7f30
```

Prepared sbatch：

```text
/home/xiaopli2/rzh/model_lamp/outputs/
stage_b4_full_data_strict_kv_20260729152143/
submission/submit_full_data_array.sbatch
```

Corrected validator 已绑定；global stop sentinel、safe resume、source seal、prelaunch verify 与 storage audit 均 PASS。

---

## 12. 最新 operational 状态

### 12.1 当前窗口能够确定的状态

Stage B.4 审计已经通过，并已生成可提交的 57-shard full-data package。

### 12.2 最新项目分支状态（新窗口第一轮应只读复核）

最新项目分支显示，一个 full-data chain job 已提交：

```text
JobId=4978
JobName=stage_b4_chain
JobState=RUNNING
Command=/home/xiaopli2/rzh/model_lamp/outputs/
stage_b4_full_data_chain_submission_20260729161807/
submission/submit_full_data_chain.sbatch
WorkDir=/home/xiaopli2/rzh/model_lamp
```

日志：

```text
StdOut=/home/xiaopli2/rzh/model_lamp/outputs/
stage_b4_full_data_chain_submission_20260729161807/
reports/logs/stage_b4_chain_4978.out

StdErr=/home/xiaopli2/rzh/model_lamp/outputs/
stage_b4_full_data_chain_submission_20260729161807/
reports/logs/stage_b4_chain_4978.err
```

用户曾报告没有直接找到该 submission root。因此新窗口若需要处理 baseline execution，第一步应只读执行：

```bash
scontrol show job 4978 -o
squeue -j 4978
ls -ld /home/xiaopli2/rzh/model_lamp/outputs/stage_b4_full_data_chain_submission_20260729161807
find /home/xiaopli2/rzh/model_lamp/outputs -maxdepth 2 -type d -name '*stage_b4*' -print
```

必须先确认 Job 4978 是 wrapper/chain controller、真正 array 是否已被创建，以及 output root 是否是延迟 materialization、路径误读或脚本 provenance 指向问题。

### 12.3 Full-data 运行的解释边界

即使 Job 4978 已在运行，当前仍必须保持：

```text
FULL_DATA_RESULTS_COMPLETE = false
STRICT_REPRODUCTION_READY = false
FINAL_PAPER_TABLE = not ready
```

直到：

- 57 shards 全部完成；
- 120,624 records 闭合；
- 全量 corrected validator PASS；
- 聚合、invalid audit、compression/no-compression 分组与最终 seal 完成。

---

## 13. 已冻结的评价与报告口径

### 13.1 Compression delta

Accuracy / ROUGE-L 等 higher-is-better：

```text
compression_delta = compressed_score - strict_full_score
```

LaMP-3 MAE：

```text
compression_delta = strict_full_mae - compressed_mae
```

统一解释：

```text
positive = compressed 在任务 metric direction 上更好
zero = 相同
negative = 压缩退化
```

### 13.2 Backend delta

`backend_delta` 仅用于 strict-full 与旧 frozen SDPA full 的诊断，不得与 compression delta 混用。

### 13.3 Invalid

必须区分：

```text
parser execution error
parsed_but_invalid_prediction
```

后者是模型输出质量结果，不得自动纠正，也不应被当作基础设施失败。

### 13.4 Runtime claims

当前 strict backend 支持：

- correctness；
- generation robustness；
- retention/eviction telemetry；
- compression/no-compression analysis。

不支持直接声称：

- latency speedup；
- throughput improvement；
- serving efficiency gain；
- paper-exact implementation。

---

## 14. Baseline reproduction 的最终科学结论

### 14.1 Prompt personalization

500-sample baseline 表明：

- RAG 在多数 classification/rating 任务中是强基线；
- proper_style_pag 在 LaMP-1/2/5 上具有竞争力；
- profile-based personalization 并非在所有任务上优于 RAG；
- LaMP-7 中 proper_style_pag 相对较弱，提示 rich profile 并不一定适合所有生成任务；
- ICL recent 的收益具有明显任务依赖性。

### 14.2 KV robustness

Formal pilot 与 preflight 共同表明：

- 高保留预算下仍存在压缩引起的生成差异；
- H2O 通常比 StreamingLLM 更接近 strict-full，但并非所有 cell 都更优；
- 生成任务和长 prompt 对压缩更敏感；
- prompt personalization method 会改变 token importance distribution；
- fixed budget 的含义随 prompt length 改变；
- no-compression records 必须与 actually-compressed records 分开解释；
- invalid 的主要来源不是 parser wrapper，而是压缩后模型失去合法输出约束或任务信息。

### 14.3 核心研究机会

当前证据不支持“找一个通用 KV policy 即可解决个性化 prompt 压缩”。更合理的创新方向是：

```text
根据 personalization prompt 的结构、任务、历史/profile/query 区域
动态估计 token utility，并自适应分配 KV budget。
```

---

## 15. 方法创新阶段的建议入口

新的窗口应把 baseline 当作 locked comparator，不再继续“复现式修补”。建议先完成创新问题定义，再实现方法。

### 15.1 推荐主方向：Personalization-aware Hierarchical KV Retention

核心动机：

- `no_profile / ICL / RAG / PAG` 的上下文结构不同；
- H2O/StreamingLLM 在不同 prompt method 上表现不同；
- profile、retrieved history、current query、instruction 的边际价值不同；
- 单纯依赖 attention heavy hitters 或 sink+recent 没有显式建模 personalization semantics。

可研究的机制框架：

```text
Prompt region parser
→ profile/history/query/instruction/candidate segmentation
→ region-level budget allocator
→ token-level importance estimator
→ protected minimum quota + adaptive residual budget
→ decode-time update
```

潜在贡献：

1. personalization-aware region utility；
2. task/method-adaptive budget；
3. profile/history redundancy-aware compression；
4. 保证 current query / candidate-space / instruction 的最低保留；
5. 与 attention score 结合，而不是完全替代 H2O。

### 15.2 备选方向 A：Adaptive Budget Controller

根据以下特征预测所需 budget：

```text
prompt length
method type
profile/history ratio
retrieval relevance
entropy / attention concentration
output task family
```

目标是在质量约束下最小化保留 KV 数量。

### 15.3 备选方向 B：Compression-aware Profile Distillation

不是先生成长 profile 再压缩，而是生成：

```text
budget-conditioned profile
```

例如针对 96/192/384 token cache budget，产生不同粒度、低冗余的 personalized profile。

### 15.4 备选方向 C：Personalization Utility × Attention Hybrid Score

构造：

```text
score(token)
= attention_heavy_score
+ semantic_relevance_to_query
+ personalization_utility
+ structural_priority
- redundancy_penalty
```

重点不是任意加权，而是定义可消融、可解释、可在多个 prompt methods 上泛化的 scoring mechanism。

### 15.5 备选方向 D：Pairwise Fidelity Objective

优化目标不只比较 gold metric，还显式保持：

```text
compressed generation ≈ paired strict-full generation
```

可定义：

- token-level first-divergence；
- prediction exact match；
- output distribution divergence；
- personalization-consistency score；
- task metric preservation。

---

## 16. 新创新窗口的第一阶段任务

建议将新阶段命名为：

```text
Stage C — Method Innovation and Hypothesis Validation
```

第一轮不要立即修改主 runner 或跑 full universe。应按以下顺序：

### Step 1：冻结 baseline interface

确认创新方法只能通过新的 registry entry 接入，例如：

```text
personalized_adaptive_kv_candidate
```

不得覆盖：

```text
streamingllm_strict_candidate
h2o_strict_candidate
full_kv_strict_backend
```

### Step 2：建立 evidence matrix

从已有 formal pilot、Stage B.3 和 full-data metadata 中整理：

```text
task × prompt method × policy × compression status
```

分析：

- 哪些区域/任务最敏感；
- H2O 优势来自哪里；
- StreamingLLM 失败模式；
- invalid 与 region loss/attention trajectory 的关系；
- fixed budget 与 prompt length 的关系。

### Step 3：完成文献与 novelty audit

重点覆盖：

- KV cache eviction/retention；
- context compression；
- retrieval-aware caching；
- semantic token pruning；
- adaptive budget allocation；
- personalized LLM inference；
- prompt/profile compression。

在实现前写：

```text
docs/method_innovation_landscape.md
docs/proposed_method_hypothesis.md
docs/novelty_and_overlap_audit.md
```

### Step 4：定义最小方法与消融

必须提前冻结：

- 方法输入；
- score 或 allocator；
- budget；
- protected regions；
- training-free 或 learned；
- 与 H2O/StreamingLLM 的区别；
- 失败条件；
- 消融矩阵。

### Step 5：只做小型离线/CPU sanity

先验证：

- deterministic；
- no gold leakage；
- no prompt mutation；
- same token IDs；
- budget invariant；
- cache/position correctness；
- no policy-specific retokenization。

### Step 6：小型 GPU pilot

建议先使用：

```text
5 tasks × 2 representative methods × 10–20 samples
```

与：

```text
strict-full
StreamingLLM-384
H2O-384
new method @ matched budget
```

做 paired comparison。通过后再扩展到 50-sample pilot，不得直接跑 full universe。

---

## 17. 创新阶段的隔离与版本控制边界

### 17.1 必须保持只读的 baseline 层

- frozen prompt baseline v2；
- formal 3,500-run pilot；
- Stage A seals；
- Stage B protocol；
- Stage B.2C registry；
- Stage B.1R artifacts；
- Job 4967 records；
- Stage B.3 acceptance seal；
- Stage B.4 submission seal；
- corrected validator v2。

### 17.2 新方法必须 additive

建议新增：

```text
src/kv_innovation/
scripts/run_stage_c_*.py
tests/kv_innovation/
docs/method_innovation_*.md
outputs/stage_c_*/
```

不得在旧 strict candidates 内直接打补丁后复用原方法名。

### 17.3 Baseline 与 innovation 的实验输出必须分开

所有新方法输出必须清晰标记：

```text
METHOD_INNOVATION_EXPERIMENT
NOT_BASELINE_REPRODUCTION
```

避免后续论文表格中混淆复现结果与创新结果。

---

## 18. 当前明确禁止事项

- 不再修改 parser-v1；
- 不将 parser-v2 接入正式 runner；
- 不修复或语义映射 invalid predictions；
- 不改变本地 LaMP task semantics；
- 不改变 frozen prompt methods；
- 不把 majority_profile_pag 称为 faithful PAG；
- 不把 strict Qwen adaptations 称为 paper-exact；
- 不把 correctness backend runtime 称为 speedup；
- 不启用 shared GPU prefill；
- 不使用旧 approximate KV methods 作为 strict comparator；
- 不根据 full-data 中间结果改变 budget、样本或 baseline policy；
- 不让创新方法覆盖基线 registry name；
- 不在创新方法未通过小型 paired pilot 前运行 full universe；
- 不在 baseline full-data 结果完成前生成最终论文主表。

---

## 19. 关键路径汇总

### Prompt baseline v2

```text
/home/xiaopli2/rzh/model_lamp/outputs/
proper_prompt_baselines_fullkv_main_v2_202607101101/
```

### Formal strict-KV pilot

```text
/home/xiaopli2/rzh/model_lamp/outputs/
strict_kv_method_specific_pilot_50sample_dual_gpu_20260722164046/
```

### Stage A

```text
/home/xiaopli2/rzh/model_lamp/outputs/
strict_kv_method_specific_pilot_50sample_dual_gpu_20260722164046/
stage_a_pilot_seal_20260724082727/
```

### Stage B protocol

```text
/home/xiaopli2/rzh/model_lamp/outputs/
stage_b_protocol_freeze_20260724101955/
```

### Stage B.2C profiles

```text
/home/xiaopli2/rzh/model_lamp/outputs/
stage_b2c_profile_acceptance_seal_20260727072916/
```

### Stage B.1R full-universe artifacts

```text
/home/xiaopli2/rzh/model_lamp/outputs/
stage_b1r_full_universe_artifact_materialization_20260728032254/
```

### Stage B.3 GPU preflight

```text
/home/xiaopli2/rzh/model_lamp/outputs/
stage_b3_strict_kv_gpu_preflight_20260729105031/
```

### Stage B.3 validator correction and acceptance

```text
/home/xiaopli2/rzh/model_lamp/outputs/
stage_b3_job4967_validator_correction_20260729115616/
```

### Stage B.4 audit

```text
/home/xiaopli2/rzh/model_lamp/outputs/
stage_b4_full_data_submission_audit_20260729152143/
```

### Stage B.4 prepared full-data root

```text
/home/xiaopli2/rzh/model_lamp/outputs/
stage_b4_full_data_strict_kv_20260729152143/
```

### Latest chain submission root to verify

```text
/home/xiaopli2/rzh/model_lamp/outputs/
stage_b4_full_data_chain_submission_20260729161807/
```

---

## 20. 新窗口快速交接摘要

可直接向新的 GPT/Codex 说明：

> 项目已经完成 PROPER-style prompt personalization baseline 与 StreamingLLM/H2O strict-KV correctness reproduction。500-sample prompt baseline v2 已冻结；50-sample strict-KV formal pilot 共 3,500 runs 完成；Stage A 证明 207 invalid 不是 parser wrapper 问题；Stage B 已完成 10,052 profiles、40,208 logical units 及 120,624 execution plan 的全量 artifact 封存。Job 4967 的 180-record GPU preflight 已在 corrected no-compression-aware validator 下正式接受，无需重跑。Stage B.4 全量提交审计已 PASS，计划为 57 shards、2 GPU/task、array concurrency=1。最新项目分支显示 Job 4978 `stage_b4_chain` 正在运行，但应先只读确认 chain root、实际 array creation 和输出路径。baseline reproduction 科学与工程主体已经冻结；新的窗口应独立进入 Stage C 方法创新，优先研究 personalization-aware、region-aware、adaptive-budget KV retention，不得修改或覆盖现有 baseline。

---

## 21. 最终状态标签

```text
PROJECT_PHASE = TRANSITION_FROM_BASELINE_REPRODUCTION_TO_METHOD_INNOVATION

PROMPT_BASELINE_V2_FROZEN = true
STRICT_STREAMINGLLM_REPRODUCTION_VALIDATED = true
STRICT_H2O_REPRODUCTION_VALIDATED = true
FORMAL_3500_RUN_PILOT_COMPLETE = true
STAGE_A_COMPLETE = true
STAGE_B_PROTOCOL_FROZEN = true
FULL_PROFILE_REGISTRY_COUNT = 10052
FULL_LOGICAL_UNIT_COUNT = 40208
FULL_EXPECTED_RECORD_COUNT = 120624

STAGE_B3_ACCEPTANCE_STATUS = ACCEPTED_AFTER_VALIDATOR_CORRECTION
STAGE_B3_GPU_RERUN_REQUIRED = false
STAGE_B4_AUDIT_STATUS = PASS
READY_FOR_FULL_DATA_SUBMISSION = true

LATEST_OPERATIONAL_JOB_TO_VERIFY = 4978
BASELINE_FULL_DATA_RESULTS_COMPLETE = false
STRICT_REPRODUCTION_READY = false
FINAL_PAPER_TABLE = NOT_READY

NEXT_RESEARCH_STAGE = STAGE_C_METHOD_INNOVATION
RECOMMENDED_PRIMARY_DIRECTION = PERSONALIZATION_AWARE_HIERARCHICAL_ADAPTIVE_KV_RETENTION
BASELINE_ARTIFACTS = READ_ONLY
NEW_METHOD_IMPLEMENTATION = ADDITIVE_ONLY
```

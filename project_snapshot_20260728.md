# Project Snapshot：LaMP Personalized Prompt Baselines and Strict KV Robustness

更新时间：2026-07-28  
项目路径：`/home/xiaopli2/rzh/model_lamp/`  
当前 Git commit：`e0795fed46cac265f85b2fc21ab10f3311723ed7`  
上一版快照：`/mnt/data/project_snapshot_20260724.md`  
用途：供新的 GPT / Codex 窗口快速恢复完整实验上下文、冻结结论、关键路径、验收状态和下一步动作。  

> 本文是项目交接快照，不是自动提交 Slurm 的执行 Prompt。新 Codex 必须先阅读、核对当前文件和 manifest，再根据用户明确授权行动。

---

## 0. 一句话结论

项目已经完成从 strict-KV formal pilot 到 Stage B 全量输入 artifact 层的全部冻结与封存：

```text
FORMAL_3500_RUN_PILOT_COMPLETE
STAGE_A_COMPLETE
STAGE_B_PROTOCOL_FROZEN
FULL_PROFILE_GENERATION_ACCEPTED_AND_SEALED
FULL_UNIVERSE_ARTIFACT_MATERIALIZATION_COMPLETE
PROFILE_REGISTRY_COUNT = 10,052
DEPENDENCY_ARTIFACT_COUNT = 40,208
PROMPT_ARTIFACT_COUNT = 40,208
TOKEN_ARTIFACT_COUNT = 40,208
LOGICAL_UNIT_COUNT = 40,208
EXPECTED_MODEL_RUN_COUNT = 120,624
PREFLIGHT_READY_CASE_COUNT = 180
PREFLIGHT_BLOCKED_CASE_COUNT = 0
READY_FOR_FULL_DATA_GPU_PREFLIGHT = true
FULL_DATA_MODEL_RUN_STARTED = false
STRICT_REPRODUCTION_READY = false
```

当前不再需要：

- 修改 parser；
- 调试 strict-KV backend；
- 生成 profile；
- 构建 prompt/token artifacts；
- 修复 old-500 输入回归。

下一步唯一正确动作是：

```text
Stage B.3 — Full-Data Strict-KV GPU Preflight
```

即使用已经冻结的 180 个 preflight logical units，真实运行 paired：

```text
1 × full_kv_strict_backend
1 × streamingllm_strict_candidate @ 384
1 × h2o_strict_candidate @ 384
```

GPU preflight 全部验收通过后，才可以重新校准成本并规划 189 个 full-data shards；不得直接提交 120,624-run 主实验。

---

## 1. 当前研究问题

项目研究的是：在 Personalized LLM 输入中，不同 prompt personalization 方法与严格 KV-cache retention policy 之间是否存在稳定的交互，以及压缩后的生成质量相对于 paired strict-full reference 如何变化。

当前完整数据阶段的核心问题是：

```text
在完整 LaMP labeled evaluation universe 中，
以 budget=384 为 primary high-retention operating point，
StreamingLLM 和 H2O 相对于同输入 strict-full reference 的质量变化，
是否复现 formal pilot 中观察到的 task × prompt-method × KV-policy 交互？
```

当前 backend 用于：

- correctness；
- generation robustness；
- KV retention / eviction telemetry；
- compression 与 no-compression 分组分析。

当前 backend **不支持**直接声称：

- latency speedup；
- throughput improvement；
- serving efficiency gain；
- paper-exact StreamingLLM / H2O reproduction。

---

## 2. 已冻结的完整实验范围

### 2.1 Primary tasks

```text
LaMP-1
LaMP-2
LaMP-3
LaMP-5
LaMP-7
```

### 2.2 LaMP-4 状态

```text
LaMP-4 = EXCLUDED_PENDING_STRICT_PILOT
```

LaMP-4 已做过旧 full-KV baseline，但没有进入 50-sample strict-KV formal pilot，因此不得静默加入 Stage B 主实验。后续如需加入，必须单独完成 strict pilot、协议冻结和用户授权。

### 2.3 Primary prompt methods

```text
no_profile
icl_recent
rag
proper_style_pag
```

对应含义：

- `no_profile`：无 history、profile、retrieval 的非个性化 control；
- `icl_recent`：使用冻结的 recent-history ICL examples；
- `rag`：使用冻结的 query-relevant history retrieval，不生成 profile；
- `proper_style_pag`：Qwen-generated rich profile + frozen top-1 BM25 history + current task input/instruction。

`proper_style_pag` 是本地 Qwen-based PROPER / Tan-style approximation，不能称为 paper-exact。

以下方法不属于当前完整主实验：

```text
majority_profile_pag
streamingllm_approx
h2o_shared
window_kv
legacy H2O online prefill
```

### 2.4 Primary KV conditions

```text
full_kv_strict_backend
streamingllm_strict_candidate @ kv_budget=384
h2o_strict_candidate @ kv_budget=384
```

H2O 必须保持：

```text
prefill_mode = paper_style_full_prompt
```

全局必须保持：

```text
shared_prefill = off
parser_v1 = primary
parser_v2 = offline-only sensitivity
primary_budget = 384
```

96 / 192 只保留为 pilot sensitivity / stress evidence，不自动扩展到完整 universe。

---

## 3. Task semantics：禁止回退或重解释

### LaMP-1

任务：citation identification。  
当前 query 包含 candidate labels，输出只允许是当前 candidate label。  
历史中禁止：

- historical gold 泄漏；
- 伪造 citation decision；
- 将当前 candidate labels 混入历史示例。

### LaMP-2

任务：本地 Article / News Category Classification。  
不是 LaMP-2M movie tagging。  
非法 label 必须保持 invalid，不得自动映射。

### LaMP-3

任务：1–5 rating prediction。  
Primary metric：MAE。  
不得：

- clamp；
- round；
- 将非法输出映射到 1–5；
- 以 accuracy 替代 MAE。

### LaMP-5

使用当前冻结的开放式生成定义。  
Primary metric：ROUGE-L。

### LaMP-7

任务：tweet paraphrasing。  
不得回退为 next-tweet generation。

---

## 4. Metric 与报告口径

对 accuracy、ROUGE-L 等 higher-is-better 指标：

```text
compression_delta = compressed_score - strict_full_score
```

对 LaMP-3 MAE：

```text
compression_delta = strict_full_mae - compressed_mae
```

统一解释：

```text
positive = compressed condition 在任务 metric direction 上更好
zero     = 相同
negative = compressed condition 退化
```

`backend_delta` 仅用于 strict-full 与旧 frozen SDPA full 的 backend diagnosis，不能与 compression delta 混用。

正式报告必须按真实 telemetry 同时给出：

```text
ALL_RECORDS
ACTUALLY_COMPRESSED
NO_COMPRESSION
```

不能只根据 `prompt_tokens > 384` 判断真实是否压缩；这只能用于 preflight 前的 expected classification。

---

## 5. Formal 3500-run pilot 与 Stage A

### 5.1 Formal pilot root

```text
/home/xiaopli2/rzh/model_lamp/outputs/
strict_kv_method_specific_pilot_50sample_dual_gpu_20260722164046/
```

实验矩阵：

```text
5 tasks × 2 methods × 50 samples × 7 conditions = 3,500 runs
```

其中每个 sample-method context：

```text
1 strict-full
3 StreamingLLM：96 / 192 / 384
3 H2O：96 / 192 / 384
```

最终：

```text
3500/3500 canonical records
3500 unique canonical keys
70/70 aggregate cells
10/10 shards PASS
fallback = 0
parser_error = 0
H2O score/cache/prefill violation = 0
StreamingLLM retention/position/cache violation = 0
shared_prefill = off
```

### 5.2 Stage A root

```text
/home/xiaopli2/rzh/model_lamp/outputs/
strict_kv_method_specific_pilot_50sample_dual_gpu_20260722164046/
stage_a_pilot_seal_20260724082727/
```

Stage A 已完成：

- parser v1 全局聚合；
- parser v1 seal；
- 207 invalid 的 gold-blind audit；
- parser v2 deterministic offline reparse；
- retention / compression analysis。

207 invalid 分类：

```text
EMPTY_OR_NONANSWER = 160
OUT_OF_LABEL_SPACE = 30
SEMANTIC_PARAPHRASE_ONLY = 16
AMBIGUOUS_MULTIPLE_LEGAL_OUTPUTS = 1
conservative parser-v2 recoverable = 0
```

结论：invalid 不是简单 wrapper/parser 问题，不得继续“修 parser”或使用 gold / sibling predictions 纠正。

Parser 状态：

```text
parser_v1 = FROZEN PRIMARY
parser_v2 = FROZEN OFFLINE-ONLY SENSITIVITY
```

384 pilot telemetry：

```text
actually compressed = 386/500 = 77.2%
no compression      = 114/500 = 22.8%
```

384 的定义是：

```text
PRIMARY_HIGH_RETENTION_OPERATING_POINT
```

不是 globally optimal budget，也不是纯 strong-compression setting。

---

## 6. Stage B Protocol Freeze

Output root：

```text
/home/xiaopli2/rzh/model_lamp/outputs/
stage_b_protocol_freeze_20260724101955/
```

Git commit：

```text
e0795fed46cac265f85b2fc21ab10f3311723ed7
```

主要结果：

```text
PRIMARY_TASKS = LaMP-1,2,3,5,7
LaMP-4 = EXCLUDED_PENDING_STRICT_PILOT
primary eligible samples = 10,052
pilot-50 records = 250
confirmatory remainder = 9,802
old-500 sample contexts = 2,500
old-500 task-method regression rows = 10,000
logical units = 40,208
planned model runs = 120,624
```

协议冻结最初发现三个 blocker：

1. strict runner 不支持 `icl_recent` artifact registry；
2. proper profiles 只覆盖旧 2,500；
3. full-universe prompt/token artifacts 尚未 materialize。

---

## 7. Stage B.1 初始 blocker resolution

Output root：

```text
/home/xiaopli2/rzh/model_lamp/outputs/
stage_b1_blocker_resolution_20260725134338/
```

完成：

- strict runner artifact registry 识别 `icl_recent`；
- 采用统一 artifact-consumer contract；
- 未新增 policy-specific dynamic prompt branch；
- 冻结 ICL builder、ordering、formatting；
- profile key schema 审计。

Profile 审计结论：

```text
PROFILE_KEY_SCHEMA = task + user_id
UNIQUE_PROFILES_REQUIRED = 10,052
EXISTING_PROFILE_COVERAGE = 2,500
MISSING_PROFILE_COUNT = 7,552
```

因此进入 Stage B.2 profile generation。

---

## 8. Stage B.2A：Profile generation smoke

Smoke root：

```text
/home/xiaopli2/rzh/model_lamp/outputs/
stage_b2_profile_generation_smoke_20260727030325/
```

Slurm Job：

```text
Job 4878
COMPLETED
ExitCode = 0:0
elapsed = 00:01:17
```

Smoke：

```text
25/25 completion markers
25/25 metadata
25/25 records
25/25 VALID
missing = 0
failed = 0
empty raw = 0
empty normalized = 0
```

验证通过：

- profile prompt；
- token IDs；
- generation config；
- source history；
- cache key；
- raw / normalized persistence；
- heartbeat / progress / active_workers；
- safe resume；
- proper-style top-1 BM25 builder readability；
- 冻结旧 2,500-profile cache 未变化。

Smoke token/runtime：

```text
input tokens: 272–6991, median 2261
output tokens: 131–192, median 192
runtime median: 2.80 s / profile
```

```text
PROFILE_GENERATION_SMOKE_ACCEPTANCE = PASS
```

---

## 9. Stage B.2B：Full 7,552-profile generation

Source generation root：

```text
/home/xiaopli2/rzh/model_lamp/outputs/
stage_b2_full_profile_generation_20260727035321/
```

Slurm Job：

```text
Job 4883
COMPLETED
ExitCode = 0:0
2 GPUs
wall time = 02:53:03
```

Workers：

```text
worker_0 = 3776/3776
worker_1 = 3776/3776
aggregate = 7552/7552
failed = 0
missing = 0
duplicate = 0
```

Artifacts：

```text
raw = 7,552
normalized = 7,552
metadata = 7,552
completion = 7,552
records = 7,552
failure records = 0
validation_status = VALID for all
```

Provenance mismatch：

```text
prompt = 0
token IDs = 0
generation config = 0
source history = 0
cache key = 0
model = 0
chat template = 0
```

Profile statistics：

```text
empty raw = 0
empty normalized = 0
normalized hash unique = 7,552
output tokens min = 91
output tokens median = 192
output tokens max = 192
runtime median = 2.8061 s
```

旧 cache / smoke protection：

```text
old 2,500-profile primary-task SHA256 changed = 0
Stage B.2A frozen 128-file snapshot changed = 0
```

GPU binding：

```text
Slurm CUDA_VISIBLE_DEVICES = 2,3
两个独立 worker 在各自单 GPU 环境中均记录 local device = cuda:0
```

这不表示 GPU 冲突，而是独立进程局部映射。

---

## 10. Stage B.2C：Profile acceptance、unified registry 与 seal

Acceptance/seal root：

```text
/home/xiaopli2/rzh/model_lamp/outputs/
stage_b2c_profile_acceptance_seal_20260727072916/
```

状态：

```text
STAGE_B2C_STATUS = FULL_PROFILE_GENERATION_ACCEPTED_AND_SEALED
TESTS = 50 PASS / 0 FAIL / 0 BLOCKED
SOURCE_PROFILE_FILES_MODIFIED = false
FROZEN_FILES_MODIFIED = false
```

Submission provenance：

```text
MATERIALIZED
POSTHOC_RECONSTRUCTED_FROM_VERIFIED_SLURM_AND_ARTIFACT_EVIDENCE
```

Actual execution：

```text
MATERIALIZED_AND_VERIFIED
```

Acceptance：

```text
ACCEPTANCE_DECISION = ACCEPTED
VALID_NEW_PROFILE_COUNT = 7,552
MISSING = 0
FAILED = 0
DUPLICATE = 0
EMPTY = 0
PROVENANCE_MISMATCH = 0
BUILDER_UNREADABLE = 0
TOP1_BM25_VIOLATION = 0
```

Unified registry：

```text
LEGACY_PROFILE_COUNT = 2,500
NEW_PROFILE_COUNT = 7,552
UNIFIED_PROFILE_REGISTRY_COUNT = 10,052
UNIFIED_PROFILE_REGISTRY_STATUS = PASS
REGISTRY_DUPLICATE_KEY_COUNT = 0
```

Registry 是索引式统一视图，不是把新 profiles 覆盖进旧 cache。后续 `proper_style_pag` 只能通过 Stage B.2C sealed unified registry lookup。

最终：

```text
PROFILE_ARTIFACT_LAYER_SEALED = true
PROFILE_ARTIFACTS_COMPLETE = true
```

---

## 11. Stage B.1R：Full-universe artifact materialization

Output root：

```text
/home/xiaopli2/rzh/model_lamp/outputs/
stage_b1r_full_universe_artifact_materialization_20260728032254/
```

状态：

```text
STAGE_B1R_STATUS = FULL_UNIVERSE_ARTIFACT_MATERIALIZATION_COMPLETE
TESTS = 97 PASS / 0 FAIL / 0 BLOCKED
FROZEN_FILES_MODIFIED = false
```

### 11.1 Registry / universe

```text
PROFILE_REGISTRY_STATUS = PASS
PROFILE_REGISTRY_COUNT = 10,052
UNIVERSE_PROFILE_JOIN_STATUS = PASS
ELIGIBLE_SAMPLE_COUNT = 10,052
```

### 11.2 Dependency artifacts

```text
no_profile       = 10,052 / 10,052
icl_recent       = 10,052 / 10,052
rag              = 10,052 / 10,052
proper_style_pag = 10,052 / 10,052
TOTAL            = 40,208
```

`proper_style_pag` dependencies only use Stage B.2C sealed registry and frozen top-1 BM25 retrieval.

### 11.3 Prompt artifacts

```text
PROMPT_ARTIFACT_COUNT = 40,208
coverage = 10,052 per method
```

每个 logical unit 只有一份 canonical prompt text。

### 11.4 Token artifacts

```text
TOKEN_ARTIFACT_COUNT = 40,208
coverage = 10,052 per method
```

每个 logical unit 只有一份 canonical token-ID artifact；后续三个 KV conditions 必须共享该 token artifact，不得 policy-specific retokenization。

### 11.5 Logical units

```text
LOGICAL_UNIT_COUNT = 40,208
EXPECTED_MODEL_RUN_COUNT = 120,624
STRICT_FULL_PLANNED_COUNT = 40,208
STREAMINGLLM_PLANNED_COUNT = 40,208
H2O_PLANNED_COUNT = 40,208
STRICT_FULL_DUPLICATE_PLAN_COUNT = 0
```

每个 logical unit：

```text
(task, method, sample_id)
```

绑定唯一：

- dependency artifact；
- prompt artifact；
- token artifact；
- gold reference；
- generation config；
- parser / metric config。

### 11.6 Old-500 regression

范围：

```text
5 tasks × 500 samples × 4 methods = 10,000 rows
```

结果：

```text
DEPENDENCY_REGRESSION = PASS
PROMPT_REGRESSION = PASS
TOKEN_REGRESSION = PASS
GENERATION_CONFIG_REGRESSION = PASS
UNEXPLAINED_MISMATCH_COUNT = 0
```

Prediction regression：

```text
NOT_EXECUTED_REQUIRES_FUTURE_MODEL_RUN
```

这是正确状态。旧 SDPA full-KV prediction 不能代替新的 strict-full reference。

### 11.7 Real token statistics

```text
min = 51
p50 = 496
p95 = 1,588
max = 6,971
prompt_tokens <= 384 = 16,231
prompt_tokens > 384  = 23,977
```

注意：

- `>384` 仅表示 expected compression candidate；
- `<=384` 也不必然等于 runtime no-compression；
- 最终必须依赖真实 KV telemetry。

### 11.8 Revised workload

```text
REVISED_ESTIMATED_GPU_HOURS = 3013.3411369692994
REVISED_PLANNED_SHARD_COUNT = 189
MAX_ESTIMATED_SHARD_HOURS = 7.999923611111111
```

这仍然只是基于 token / pilot timing 的估算，不是实际 runtime。GPU preflight 后必须重新校准。

### 11.9 Preflight manifest

```text
PREFLIGHT_CASE_COUNT = 180
PREFLIGHT_READY_CASE_COUNT = 180
PREFLIGHT_BLOCKED_CASE_COUNT = 0
ARTIFACT_SEAL_STATUS = STAGE_B1R_ARTIFACT_LAYER_SEALED
READY_FOR_FULL_DATA_GPU_PREFLIGHT = true
```

---

## 12. 当前精确状态

```text
PROMPT_BASELINE_V2_FROZEN
FORMAL_3500_RUN_PILOT_COMPLETE
PARSER_V1_ARTIFACTS_SEALED
PARSER_V2_OFFLINE_ONLY_AND_FROZEN
RETENTION_ANALYSIS_COMPLETE
STAGE_A_COMPLETE
STAGE_B_PROTOCOL_FROZEN
STAGE_B2_PROFILE_GENERATION_COMPLETE
STAGE_B2C_PROFILE_ARTIFACT_LAYER_SEALED
STAGE_B1R_FULL_UNIVERSE_ARTIFACT_LAYER_SEALED

FULL_EVALUATION_UNIVERSE = 10,052
FULL_DATA_METHODS = no_profile, icl_recent, rag, proper_style_pag
FULL_DATA_PRIMARY_BUDGET = 384
STRICT_FULL_PAIRED_REFERENCE = REQUIRED
SHARED_PREFILL = OFF

DEPENDENCY_ARTIFACTS_COMPLETE = true
PROMPT_ARTIFACTS_COMPLETE = true
TOKEN_ARTIFACTS_COMPLETE = true
LOGICAL_UNITS_COMPLETE = true
OLD_500_INPUT_REGRESSION_COMPLETE = true
UNEXPLAINED_MISMATCH_COUNT = 0

READY_FOR_FULL_DATA_GPU_PREFLIGHT = true
STRICT_KV_PREFLIGHT_STARTED = false
FULL_DATA_MODEL_RUN_STARTED = false
STRICT_REPRODUCTION_READY = false
FINAL_PAPER_TABLE = NOT_READY
```

---

## 13. 下一步：Stage B.3 Full-Data Strict-KV GPU Preflight

### 13.1 目的

GPU preflight 不是再检查 artifact 文件是否存在，而是验证 sealed full-data artifacts 能否通过真实模型和 strict-KV runner 完成 paired execution contract。

必须验证：

1. artifact consumer 能真实加载四种方法；
2. strict-full / StreamingLLM / H2O 的输入完全一致；
3. strict-full 每 logical unit 只执行一次；
4. H2O 保持 paper-style full-prompt prefill；
5. StreamingLLM / H2O KV invariants 全部通过；
6. compression telemetry 可区分 actual compression 与 no-compression；
7. incremental persistence / heartbeat / progress / safe resume 可用；
8. 真实 timing 可用于校准 3013 GPU-hours 和 189-shard 计划。

### 13.2 提交前必须先确认 180-case 语义

新 Codex 的第一个高优先级检查是读取：

```text
/home/xiaopli2/rzh/model_lamp/outputs/
stage_b1r_full_universe_artifact_materialization_20260728032254/
preflight/
```

确认：

```text
PREFLIGHT_CASE_COUNT = 180
```

究竟表示：

```text
180 logical units
```

还是：

```text
180 condition rows
```

冻结设计预期应为 **180 logical units**。若如此，expected records 必须是：

```text
strict-full = 180
StreamingLLM-384 = 180
H2O-384 = 180
TOTAL = 540 records
```

如果 manifest 实际是 180 condition rows，必须先只读修正 expected matrix / preflight plan，再提交。不得带着计数歧义运行。

### 13.3 每个 preflight logical unit 的 paired contract

```text
1 × full_kv_strict_backend
1 × streamingllm_strict_candidate @ 384
1 × h2o_strict_candidate @ 384
```

三者必须共享：

```text
logical_unit_id
sample_id
method
dependency_artifact_id
prompt_artifact_id
prompt_text_sha256
token_artifact_id
token_ids_sha256
generation_config_sha256
gold_reference_id
parser config
metric config
```

不得在 KV policy branch 中：

- rebuild prompt；
- rerun retrieval；
- reselect ICL examples；
- lookup different profile；
- retokenize。

### 13.4 Strict-full 验收

必须验证：

```text
strict-full records = expected logical units
strict-full duplicate records = 0
strict-full missing = 0
strict-full fallback = 0
```

StreamingLLM 与 H2O 必须引用同一个 strict-full record/reference；不得使用旧 SDPA full-KV。

### 13.5 StreamingLLM-384 验收

必须保持冻结配置，例如 sink size 等从现有 artifact/runner 读取，不得猜测修改。

至少要求：

```text
kv_budget = 384
fallback = 0
parser_error = 0
position violation = 0
cache violation = 0
retention violation = 0
```

### 13.6 H2O-384 验收

至少要求：

```text
kv_budget = 384
prefill_mode = paper_style_full_prompt
fallback = 0
parser_error = 0
score violation = 0
cache violation = 0
prefill violation = 0
```

任何 H2O 记录使用 legacy / online prefill，整个 preflight 必须停止，不得扩大到 full-data run。

### 13.7 Durability 验收

必须真实验证：

```text
incremental persistence
per-record durable write
heartbeat
worker progress
global progress
active_workers
safe resume
duplicate prevention
missing-record detection
failure isolation
```

建议继续使用已通过 formal pilot 的工程架构：

```text
2 GPUs per Slurm task
2 independent context workers
1 worker per GPU
incremental persistence = on
heartbeat / progress = on
safe resume = on
shared prefill = off
```

但具体 sbatch、partition、time、memory 必须从当前项目已验证配置恢复，不能凭空猜测。

### 13.8 Preflight 覆盖范围

180-case manifest 应覆盖：

- 5 primary tasks；
- 4 prompt methods；
- shortest / median / longest prompts；
- prompt max 6,971 token 的长尾；
- `prompt_tokens <= 384` expected no-prefill-compression candidates；
- `prompt_tokens > 384` expected compression candidates；
- empty / short / large history；
- special Unicode；
- label / candidate-space boundaries；
- classification；
- LaMP-3 regression；
- open generation；
- no_profile / ICL / RAG / proper profile+BM25。

Selection 必须保持：

```text
deterministic
gold-blind
prediction-blind
metric-blind
```

### 13.9 Preflight 理想验收状态

若 180 logical units：

```text
EXPECTED_TOTAL_RECORDS = 540
ACTUAL_TOTAL_RECORDS = 540

STRICT_FULL = 180
STREAMINGLLM_384 = 180
H2O_384 = 180

missing = 0
failed = 0
duplicate = 0
fallback = 0
parser_error = 0

prompt hash mismatch = 0
token hash mismatch = 0
generation config mismatch = 0
gold reference mismatch = 0
strict-full duplicate = 0

StreamingLLM invariant violation = 0
H2O invariant violation = 0
H2O prefill mode violation = 0

progress = COMPLETED
active_workers = 0
heartbeat present = true
safe resume = PASS
```

通过后才能：

```text
READY_FOR_FULL_DATA_MODEL_RUN = true
FULL_DATA_MODEL_RUN_STARTED = false
STRICT_REPRODUCTION_READY = false
```

---

## 14. Preflight 后必须重新校准 workload

当前估算：

```text
3013.3411 GPU-hours
189 shards
max estimated shard ≈ 8 hours
```

Preflight 完成后必须使用实际数据更新：

- strict-full runtime；
- StreamingLLM runtime；
- H2O runtime；
- task × method runtime；
- prompt token count 与 runtime 关系；
- classification vs open-generation；
- model load / shard startup overhead；
- long prompt tail；
- 双 worker imbalance；
- actual compression vs no-compression cost。

只允许更新：

- runtime model；
- shard packing；
- resource estimate；
- time limits。

不得根据 preflight 结果修改：

- 样本集合；
- task集合；
- prompt methods；
- budget 384；
- prompt内容；
- tokenizer；
- generation config；
- metric；
- parser；
- KV algorithm。

---

## 15. 新 Codex 的建议第一轮动作

新窗口开始后，不要立即写新 runner 或提交 Slurm。应按以下顺序：

### Step 1：只读恢复状态

读取：

```text
Stage B.1R report/readiness/seal
preflight_case_manifest_ready.jsonl
preflight_readiness_summary.json
preflight_expected_matrix.json
preflight_acceptance_criteria.json
preflight_stop_conditions.json
preflight_command_plan.md
stage_b_logical_units.jsonl
full_prompt_artifact_index.jsonl
full_token_artifact_index.jsonl
```

确认 current git commit、git status 和 frozen hashes。

### Step 2：核验 180-case 计数语义

输出：

```text
preflight logical units
expected strict-full records
expected StreamingLLM records
expected H2O records
expected total records
```

预期为：

```text
180 / 180 / 180 / 180 / 540
```

### Step 3：审计 runner artifact consumer

确认四方法均走 sealed artifact path，且三个 KV conditions 引用相同 prompt/token。

### Step 4：准备 Stage B.3 submission artifacts

只在用户明确授权的 Prompt 中：

- 生成 preflight output root；
- 生成 sbatch；
- 生成 pre-submission CPU checks；
- 申请 2 GPUs；
- 启动 2 independent workers；
- 提交一次 preflight Job；
- 报告 Job ID 和 output root；
- 立即停止，不持续轮询。

### Step 5：等待用户反馈 Job 状态

不要自动：

- 验收结果；
- 修复失败；
- 重提；
- 提交 189 full-data shards。

---

## 16. 当前明确停止边界

### 绝对不能做

- 继续修改 parser v1；
- 将 parser v2 接入正式 runner；
- 修复或重解释 207 invalid；
- 修改 metrics；
- 修改 prompt semantics；
- 修改 task semantics；
- 重生成 profiles；
- 修改 Stage B.2C unified registry；
- 重新 materialize prompts/tokens，除非只读验证发现确凿损坏；
- 使用旧 SDPA full-KV 代替 strict-full；
- 启用 shared GPU prefill；
- 使用 approximate KV methods；
- 加入 LaMP-4；
- 加入 budget 96/192 到 full-data main run；
- 将 `prompt_tokens > 384` 直接等同于实际压缩；
- 将 correctness backend runtime 写成 speedup claim；
- 根据 preflight 中间性能改方法、样本或预算；
- 在 preflight 通过前提交 189 full-data shards；
- 自动更新 strict aliases；
- 生成 final paper table；
- 声称 STRICT_REPRODUCTION_READY。

### 必须停止并报告

出现以下任一情况：

- preflight case count语义不清；
- prompt/token/config/gold hash mismatch；
- method artifact lookup mismatch；
- strict-full duplicate/missing；
- StreamingLLM fallback或invariant violation；
- H2O非paper-style prefill；
- H2O score/cache/prefill violation；
- parser error；
- missing/duplicate records；
- heartbeat/progress/resume失败；
- OOM或最长prompt失败；
- 两GPU worker绑定异常；
- frozen code/config发生变化。

不得边跑边修后继续扩大实验。

---

## 17. 关键路径汇总

### Historical snapshots

```text
/home/xiaopli2/rzh/model_lamp/project_snapshot_20260707.md
/home/xiaopli2/rzh/model_lamp/project_snapshot_20260721.md
/home/xiaopli2/rzh/model_lamp/project_snapshot_20260724.md
/home/xiaopli2/rzh/model_lamp/project_snapshot_20260714.md
```

### Formal pilot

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

### Stage B Protocol Freeze

```text
/home/xiaopli2/rzh/model_lamp/outputs/
stage_b_protocol_freeze_20260724101955/
```

### Stage B.1 initial blocker resolution

```text
/home/xiaopli2/rzh/model_lamp/outputs/
stage_b1_blocker_resolution_20260725134338/
```

### Stage B.2A profile smoke

```text
/home/xiaopli2/rzh/model_lamp/outputs/
stage_b2_profile_generation_smoke_20260727030325/
```

### Stage B.2B full profile generation

```text
/home/xiaopli2/rzh/model_lamp/outputs/
stage_b2_full_profile_generation_20260727035321/
```

### Stage B.2C profile acceptance / registry / seal

```text
/home/xiaopli2/rzh/model_lamp/outputs/
stage_b2c_profile_acceptance_seal_20260727072916/
```

### Stage B.1R full-universe dependencies/prompts/tokens

```text
/home/xiaopli2/rzh/model_lamp/outputs/
stage_b1r_full_universe_artifact_materialization_20260728032254/
```

---

## 18. 新窗口快速交接摘要

可直接向新 Codex 说明：

> 项目已完成 strict-KV formal pilot、Stage A parser/retention seal、Stage B protocol freeze、10,052-profile generation/acceptance、以及完整 universe 的四方法 dependency/prompt/token materialization。当前有 40,208 个 sealed logical units，对应 120,624 个计划运行；old-500 dependency/prompt/token/config regression 全部通过，unexplained mismatch 为 0。真实 prompt token 范围为 51–6,971，当前成本估算为 3,013 GPU-hours、189 shards。180 个 preflight cases 已全部 READY。下一步不是主实验，而是 Stage B.3 strict-KV GPU preflight：先确认 180 cases 是否表示 180 logical units（预期 540 records），再使用两张 GPU、两个独立 workers 提交一次 paired strict-full / StreamingLLM-384 / H2O-384 preflight。提交后报告 Job ID 并停止，不自动验收或提交全量 shards。

---

## 19. 最终状态标签

```text
PROJECT_STAGE = STAGE_B3_PREFLIGHT_READY

PRIMARY_TASKS = LaMP-1,LaMP-2,LaMP-3,LaMP-5,LaMP-7
PRIMARY_METHODS = no_profile,icl_recent,rag,proper_style_pag
PRIMARY_KV_BUDGET = 384
H2O_PREFILL_MODE = paper_style_full_prompt
SHARED_PREFILL = off

FULL_UNIVERSE_COUNT = 10,052
PROFILE_REGISTRY_COUNT = 10,052
DEPENDENCY_ARTIFACT_COUNT = 40,208
PROMPT_ARTIFACT_COUNT = 40,208
TOKEN_ARTIFACT_COUNT = 40,208
LOGICAL_UNIT_COUNT = 40,208
EXPECTED_FULL_MODEL_RUN_COUNT = 120,624

OLD_500_INPUT_REGRESSION = PASS
UNEXPLAINED_MISMATCH_COUNT = 0

PREFLIGHT_CASE_COUNT = 180
PREFLIGHT_READY_COUNT = 180
PREFLIGHT_BLOCKED_COUNT = 0
READY_FOR_FULL_DATA_GPU_PREFLIGHT = true

STRICT_KV_PREFLIGHT_STARTED = false
FULL_DATA_MODEL_RUN_STARTED = false
STRICT_REPRODUCTION_READY = false
FINAL_PAPER_TABLE = NOT_READY

NEXT_AUTHORIZED_ACTION =
AUDIT_AND_SUBMIT_STAGE_B3_STRICT_KV_GPU_PREFLIGHT_AFTER_USER_APPROVAL
```

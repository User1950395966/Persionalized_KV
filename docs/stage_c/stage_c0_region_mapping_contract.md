# Stage C.0 Token-to-Region Mapping Contract

## Contract

1. 输入只能是 frozen token IDs、frozen prompt text、frozen builder structure 与 exact markers。
2. 禁止 tokenizer encode、offset re-tokenization、fuzzy match 和 approximate substring alignment。
3. 从 Qwen tokenizer JSON 读取 ID-to-token vocabulary，仅反演 ByteLevel bytes。
4. 拼接全部 token bytes 后 strict UTF-8 decode；token IDs 的 canonical SHA256 必须保持不变。
5. decoded sequence 必须与 saved rendered prompt exact 相等，或满足 tokenizer JSON 明确声明的全串 NFC normalization。
6. prompt shell 与 task template marker 必须 exact、unique、order-preserving；否则 fail closed。
7. token 跨 semantic 或 UTF-8 character boundary 时设 `boundary_ambiguous=true`，并按 byte overlap 保存各 region fraction，不强制单一标签。
8. 每个 token 的 region fractions 必须和为 1；全 prompt coverage 必须为 100%。

## H2O / Streaming Prompt-End Contract

- StreamingLLM 使用 `logical_position == prompt_length - 1` 的唯一 prefill-end row；不混入 generation token。
- H2O 对 compressed prefill 使用唯一 `initial_prefill_selection` event，恢复 28 layers × 4 KV heads = 112 layouts。
- H2O 同时报 entry-weighted、union、intersection 与 mean-layout-coverage；layer/head/token 不作为独立统计样本。
- prompt 未在 prefill 压缩但在 decode 阶段发生 eviction 的 context 标记为 `DECODE_ONLY`；其 prompt-end region retention 为 1，不伪造 prefill loss。
- `ACTUALLY_COMPRESSED/NO_COMPRESSION` 直接采用 Stage A parser-v1 compression seal 的 `ever_compressed` 定义。

## Validation Result

```text
REGION_MAPPING_VALIDATION = PASS
ANNOTATED_CONTEXTS = 560
FORMAL_CONTEXTS = 500
STAGE_B3_SANITY_CONTEXTS = 60
ANNOTATED_FROZEN_TOKENS = 396069
REGION_ANNOTATION_COVERAGE = 1.0
BOUNDARY_AMBIGUOUS_TOKEN_COUNT = 1796
BOUNDARY_AMBIGUOUS_RATE = 0.004535
EXPLICIT_NFC_NORMALIZATION_PROMPT_COUNT = 1
FROZEN_TOKEN_IDS_MODIFIED = false
FROZEN_PROMPTS_MODIFIED = false
```

唯一 NFC case 是 formal LaMP-5/rag sample `4148` 的历史文本 `∉` → tokenizer NFC `∉`。
`NFC(saved_rendered_prompt) == decoded_sequence` 全串成立；其他 mismatch 路径仍 fail closed。

完整 per-token provenance 位于：
`outputs/stage_c0_a_offline_20260811_002307/annotations/token_region_annotations.jsonl.gz`。

# Stage C.0-B GPU B1 Request

No GPU job has been submitted. This document records the resources for a separate future authorization.

```text
WHY_GPU_REQUIRED = Qwen prompt-forward Q/K representations cannot be reconstructed from existing telemetry
EXACT_SAMPLE_COUNT = 50
TASKS = LaMP-1, LaMP-2, LaMP-3, LaMP-5, LaMP-7
METHODS = rag, proper_style_pag
GPU_COUNT = 1
MINIMUM_GPU_MEMORY = 24 GiB
RECOMMENDED_GPU_MEMORY = 40 GiB
EXPECTED_PEAK_MEMORY = 18--24 GiB
EXPECTED_RUNTIME = 30--60 minutes
CONSERVATIVE_WALLTIME = 90 minutes
MODEL_LOAD_OVERHEAD = 2--5 minutes
EXPECTED_OUTPUT_SIZE = 189--337 MiB compressed; about 421 MiB uncompressed binary estimate
OUTPUT_ROOT = outputs/stage_c0_b_gpu_b1_<timestamp>/
GPU_JOB_NOT_SUBMITTED = true
```

The estimate uses Qwen BF16 baseline peak allocation around 14.6--14.9 GiB, accepted Stage B.3 Job 4967 timing (full-KV mean 20.86 seconds/record; job elapsed 47:09), and additional layer-local projection/bound work. B1 removes decode generation but computes two frozen Q/K spaces and per-layer summaries. OOM absence is not guaranteed.

Acceptance requires 50/50 completed contexts, 10/10 ordinary-vs-hooked equivalence checks, exact input hashes, finite normalized scores, complete layer/head/page schema, no generation, no live Stage B.4 input, and a sealed runtime/storage report. Any failed equivalence or dimensional contract stops the job as technically invalid.

Machine-readable estimate: `outputs/stage_c0_b_protocol_freeze_20260811_021020/gpu_resource_estimate.json`.

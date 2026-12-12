# model_lamp

Personalized AI and LaMP personalized inference experiments with KV-cache baselines.

## Purpose

This repository contains code, experiment configurations, and Slurm entry points for
LaMP personalized inference, KV-cache policy baselines, and personalized AI baselines.
It is a research codebase; this README does not claim or report experimental results.

## Main Components

- `src/data/` loads and normalizes local LaMP task data and task templates.
- `src/kv/` provides full, windowed, StreamingLLM-style, H2O-style, and strict-KV
  candidate backends.
- `src/personalized_ai/` contains OPPU, PER-PCS, MTA, and PROPER-style PEFT baselines.
- `src/prompt_baselines/` provides no-profile, ICL, RAG, profile, and PAG prompt methods.
- `src/evaluation/` computes task metrics and writes run artifacts.
- `src/c2kv_lamp/` contains a curated, portable subset of the C2KV x LaMP provenance,
  formatting, evaluation, and checkpoint-validation utilities.
- `scripts/` contains local runners, checks, analysis utilities, and Slurm submission scripts.
- `configs/` stores small, versioned experiment configurations and templates.

The C2KV addition is documented in [`docs/c2kv_lamp_integration.md`](docs/c2kv_lamp_integration.md)
and summarized for research review in [`docs/c2kv_lamp_research_summary.md`](docs/c2kv_lamp_research_summary.md).
It does not vendor model weights, datasets, caches, generated outputs, or the upstream
C2KV repository.

## Method Status and Naming

Method names describe the implementation in this repository, not a claim of paper-level
reproduction.

- `full_kv` is the unbounded cache reference condition.
- `window_kv` is a local fixed-window cache baseline.
- `streamingllm_approx` is a StreamingLLM-style Hugging Face KV-pruning approximation. It
  does not implement pre-RoPE key caching or rolling positional re-indexing.
- `h2o_shared` is an H2O-style shared heavy-hitter policy, not a strict H2O implementation.
- `streamingllm_strict_candidate` and `h2o_strict_candidate` are correctness-oriented
  candidates whose formal strict names remain locked.
- `proper_style_pag` is a PROPER/Tan-style prompt approximation using a local profile
  generator and top-1 BM25 retrieval. It is not a strict reproduction of the referenced
  PAG setup.
- The personalized AI runners distinguish `strict_peft` from `inference_approx`. A
  `strict_peft` result is only applicable when the required PEFT training path completed;
  matching a method name alone is not evidence of a strict paper replication.

There is no paper-final strict H2O or StreamingLLM reproduction in this repository.
Candidate implementations are explicitly named with `_candidate`; their formal names stay
locked until independent audit and parity work are complete. See `src/kv/readme.md` and
`docs/` for implementation-specific scope notes.

## Environment

Use a Python environment compatible with the local CUDA and PyTorch installation.

```bash
conda create -n lamp python=3.10
conda activate lamp
pip install -r requirements.txt
```

Install the PyTorch build appropriate for the target CUDA runtime before running GPU jobs.
The optional `rouge-score` and `safetensors` dependencies support the curated C2KV utilities.

## Local Models and Data

Model weights and LaMP data are intentionally local. Configure them through the ignored
`.env` file rather than editing tracked YAML files.

```bash
cp .env.example .env
# Edit .env with local paths.
set -a
source .env
set +a
```

`MODEL_PATH` must identify a local Hugging Face model directory. `DATA_ROOT` must identify
the directory containing the local LaMP data. YAML values use these environment variables
at load time and fail early with a clear error when a required variable is absent.

The KV robustness configurations additionally require `REFERENCE_OUTPUT_DIR` and, for the
repair configuration, `LEGACY_PILOT_OUTPUT_DIR`. These point to locally generated output
directories and are never committed.

Prompt and KV configurations can optionally pin prerequisite audit artifacts with
`TEMPLATE_METRIC_CHECK_DIR`, `LAMP1_SAFEGUARD_DIR`, and `LAMP_SCHEMA_AUDIT_DIR`. When unset,
the corresponding runner keeps its existing latest-local-output discovery behavior.

Strict KV candidate workflows can also require local frozen-reference, readiness,
diagnostic, or validation paths. See `configs/kv_strict/README.md` and the commented
variables in `.env.example`; data-derived selection manifests remain ignored.

## Slurm Workflows

Run commands from the repository root after exporting the local variables above.

```bash
set -a; source .env; set +a
sbatch scripts/submit_lamp_kv_baselines.slurm
```

Focused workflows include:

```bash
sbatch scripts/submit_prompt_kv_sanity.sh
sbatch scripts/submit_proper_prompt_baselines_fullkv_main_v2.sh
sbatch scripts/submit_kv_robustness_pilot_v2.sh
```

## Outputs and Git Policy

Runs write timestamped artifacts below `outputs/` and scheduler logs below `logs/`. Git
tracks source code, scripts, small configuration files, documentation, dependency
declarations, and templates. It intentionally excludes model weights, local datasets,
profile caches, checkpoints, WandB files, tensorboard data, logs, generated outputs,
and private environment files.

No raw or generated experiment artifact is required to reproduce the repository layout;
provide local data and model paths, then generate outputs on the target system.

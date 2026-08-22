# model_lamp Migration Guide

This document describes how to restore the repository on a new server without
altering the frozen baseline or rerunning experiments.

## 1. Clone and inspect

```bash
git clone git@github.com:User1950395966/model_lamp.git
cd model_lamp
git status
git log --oneline -3
```

The migration audit intentionally does not commit or push. Confirm the commit on the
remote before starting any new work.

## 2. Create the environment

Use Python 3.10 (or the version required by the frozen environment), install a
PyTorch build matching the target CUDA driver, then install the declared packages:

```bash
conda create -n lamp python=3.10
conda activate lamp
pip install -r requirements.txt
```

The repository does not vendor model weights, CUDA libraries, or a Conda lockfile.
Record the final environment separately if strict bit-level reproduction is needed.

## 3. Restore local inputs

Copy these items from approved storage, never from GitHub:

- the local Qwen/Hugging Face model and tokenizer;
- the LaMP dataset;
- frozen Stage B baseline/reference artifacts and Stage B4 full-data artifacts;
- frozen Stage C0 inputs, annotations, and ignored strict-KV manifests;
- any profile cache or other prerequisite artifact named by a YAML configuration.

Keep baseline artifacts read-only. Do not regenerate them during migration.

## 4. Configure paths and caches

```bash
cp .env.example .env
# edit .env with paths for this server
set -a
source .env
set +a
export HF_HOME=/path/to/huggingface-cache
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export CUDA_VISIBLE_DEVICES=0
```

At minimum, set `MODEL_PATH` and `DATA_ROOT`. Set the reference/output variables
required by the selected Stage B or strict-KV configuration. Keep `.env` ignored and
out of logs, shell history, and commits.

Some legacy/frozen Slurm helpers contain `/opt/anaconda3` or the old repository path.
Review `security_report.md` and provide a local wrapper or environment override before
submitting anything. This migration guide does not submit jobs.

## 5. CPU sanity checks

Run lightweight checks before requesting GPUs:

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -p 'test_*.py' -v
```

If `pytest` is installed in the target environment, the equivalent command is:

```bash
python -m pytest tests
```

Do not run full model generation or recreate `outputs/` as part of the migration
check. A missing local model/dataset is an expected setup error at this stage.

## 6. Frozen baseline and Stage C recovery map

- **Stage B:** source and validators are under `src/stage_b*`, `scripts/run_stage_b*`,
  `scripts/validate_stage_b*`, and the corresponding tests. Stage B full-data results
  remain external, read-only artifacts under the ignored output roots.
- **Stage C0:** protocol and audit documents are under `docs/stage_c/`; runners and
  protocol tooling are under `scripts/stage_c/`; the Q/K innovation analysis and
  contracts are under `src/kv_innovation/` and `tests/kv_innovation/`.
- **Stage C1:** additive design and intervention code is under `new/docs/`,
  `new/scripts/`, `new/src/`, and `new/tests/`. The small pilot selection manifest is
  retained at `new/manifests/stage_c1/small_pilot_manifest.jsonl`; generated outputs
  and its server-specific seal are deliberately excluded.

The names `streamingllm_strict_candidate` and `h2o_strict_candidate` remain candidate
implementations; this migration does not unlock formal paper-reproduction names.

## 7. Git policy after restoration

The repository tracks code, tests, protocol definitions, templates, documentation,
and dependency declarations. It excludes models, datasets, caches, logs, checkpoints,
WandB files, generated outputs, large JSONL/NPZ artifacts, credentials, and local
server snapshots. Before any future commit, run `git status --short`, inspect the
staged file list and `git diff --cached`, and verify that no frozen artifact or local
secret is included.

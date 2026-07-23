#!/bin/bash
#SBATCH --job-name=strict_kv_dual_smoke
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:30:00
#SBATCH --output=logs/strict_kv/%x_%j.out
#SBATCH --error=logs/strict_kv/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs/strict_kv outputs
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

CONDA_ROOT="${CONDA_ROOT:-/opt/anaconda3}"
if [ ! -f "${CONDA_ROOT}/etc/profile.d/conda.sh" ]; then
  echo "Conda environment is unavailable: ${CONDA_ROOT}" >&2
  exit 2
fi
source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-lamp}"

CONFIG="${CONFIG:-configs/kv_strict/strict_kv_method_specific_pilot_50sample.yaml}"
: "${ENGINEERING_SMOKE_OUTPUT_DIR:?ENGINEERING_SMOKE_OUTPUT_DIR must name a new output directory}"
: "${STRICT_KV_SINGLE_WORKER_SMOKE_ROOT:?Set STRICT_KV_SINGLE_WORKER_SMOKE_ROOT to the local passing single-worker smoke output}"
if [ -e "${ENGINEERING_SMOKE_OUTPUT_DIR}" ]; then
  echo "engineering smoke output directory already exists: ${ENGINEERING_SMOKE_OUTPUT_DIR}" >&2
  exit 2
fi
if [ "${CONFIRM_DUAL_GPU_ENGINEERING_SMOKE:-0}" != "1" ]; then
  echo "Set CONFIRM_DUAL_GPU_ENGINEERING_SMOKE=1 after reviewing engineering tests." >&2
  exit 2
fi

echo "CONFIG: ${CONFIG}"
echo "OUTPUT_DIR: ${ENGINEERING_SMOKE_OUTPUT_DIR}"
echo "SCOPE: LaMP-2 rag frozen context orders 0,1,2,3"
echo "WORKERS: 2 independent context workers"
echo "SHARED_PREFILL_MODE: off"
echo "H2O_PREFILL_MODE: paper_style_full_prompt"
echo "FORMAL_STRICT_NAMES: locked"
echo "STRICT_REPRODUCTION_READY: false"

python -m scripts.run_strict_kv_method_specific_pilot_dual_worker \
  --config "${CONFIG}" \
  --stage smoke \
  --output-dir "${ENGINEERING_SMOKE_OUTPUT_DIR}" \
  --workers 2 \
  --context-orders 0,1,2,3 \
  --heartbeat-seconds 30 \
  --shared-prefill-mode off \
  --frozen-smoke-reference "${STRICT_KV_SINGLE_WORKER_SMOKE_ROOT}"

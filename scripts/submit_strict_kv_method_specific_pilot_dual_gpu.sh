#!/bin/bash
#SBATCH --job-name=strict_kv_pilot_50_dual
#SBATCH --array=0-3%1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=23:30:00
#SBATCH --output=logs/strict_kv/%x_%A_%a.out
#SBATCH --error=logs/strict_kv/%x_%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs/strict_kv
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
: "${PILOT_OUTPUT_DIR:?PILOT_OUTPUT_DIR must name the prepared new formal pilot root}"
: "${SMOKE_REPORT:?SMOKE_REPORT must identify the passing dual-GPU engineering smoke report}"
if [ ! -d "${PILOT_OUTPUT_DIR}" ]; then
  echo "prepared formal output directory is unavailable: ${PILOT_OUTPUT_DIR}" >&2
  exit 2
fi
if [ ! -f "${SMOKE_REPORT}" ]; then
  echo "passing dual-GPU smoke report is unavailable: ${SMOKE_REPORT}" >&2
  exit 2
fi
if [ "${CONFIRM_STRICT_KV_METHOD_SPECIFIC_DUAL_GPU_PILOT:-0}" != "1" ]; then
  echo "Set CONFIRM_STRICT_KV_METHOD_SPECIFIC_DUAL_GPU_PILOT=1 after reviewing preflight." >&2
  exit 2
fi
case "${SLURM_ARRAY_TASK_ID:-}" in
  0|1|2|3) ;;
  *)
    echo "Batch 1 only permits array indices 0,1,2,3; received ${SLURM_ARRAY_TASK_ID:-unset}" >&2
    exit 2
    ;;
esac

echo "CONFIG: ${CONFIG}"
echo "PILOT_OUTPUT_DIR: ${PILOT_OUTPUT_DIR}"
echo "SMOKE_REPORT: ${SMOKE_REPORT}"
echo "ARRAY_TASK_ID: ${SLURM_ARRAY_TASK_ID}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
echo "WORKERS: 2 independent context workers"
echo "SHARED_PREFILL_MODE: off"

python -m scripts.run_strict_kv_method_specific_pilot_dual_worker \
  --config "${CONFIG}" \
  --stage shard \
  --output-dir "${PILOT_OUTPUT_DIR}" \
  --shard-index "${SLURM_ARRAY_TASK_ID}" \
  --smoke-report "${SMOKE_REPORT}" \
  --workers 2 \
  --resume \
  --heartbeat-seconds 30 \
  --shared-prefill-mode off

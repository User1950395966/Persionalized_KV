#!/bin/bash
#SBATCH --job-name=strict_kv_pilot_50
#SBATCH --array=0-3%1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=23:30:00
#SBATCH --output=logs/strict_kv/%x_%A_%a.out
#SBATCH --error=logs/strict_kv/%x_%A_%a.err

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
: "${PILOT_OUTPUT_DIR:?PILOT_OUTPUT_DIR must name a new directory with a passing preflight_report.json}"
: "${SMOKE_REPORT:?SMOKE_REPORT must point to a passing smoke_report.json}"

if [ "${CONFIRM_STRICT_KV_METHOD_SPECIFIC_PILOT:-0}" != "1" ]; then
  echo "Set CONFIRM_STRICT_KV_METHOD_SPECIFIC_PILOT=1 only after review of a passing smoke report." >&2
  exit 2
fi

echo "CONFIG: ${CONFIG}"
echo "OUTPUT_DIR: ${PILOT_OUTPUT_DIR}"
echo "SMOKE_REPORT: ${SMOKE_REPORT}"
echo "SHARD: ${SLURM_ARRAY_TASK_ID}/10"
echo "SCOPE: strict full once per context plus two candidates at budgets 96, 192, 384"
echo "H2O_PREFILL_MODE: paper_style_full_prompt"
echo "FORMAL_STRICT_NAMES: locked"
echo "STRICT_REPRODUCTION_READY: false"

python -m scripts.run_strict_kv_method_specific_pilot_50sample   --config "${CONFIG}" --stage shard --output-dir "${PILOT_OUTPUT_DIR}"   --shard-index "${SLURM_ARRAY_TASK_ID}" --smoke-report "${SMOKE_REPORT}"

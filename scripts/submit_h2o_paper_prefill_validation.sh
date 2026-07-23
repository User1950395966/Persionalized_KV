#!/bin/bash
#SBATCH --job-name=h2o_paper_prefill
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=12:00:00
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

CONFIG="${CONFIG:-configs/kv_strict/h2o_paper_prefill_validation.yaml}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d%H%M)}"
OUTPUT_ROOT="$(grep -m1 '^output_root:' "${CONFIG}" | cut -d':' -f2- | xargs)"
OUTPUT_DIR="${OUTPUT_ROOT}_${RUN_ID}"

if [ "${CONFIRM_H2O_PAPER_PREFILL_VALIDATION:-0}" != "1" ]; then
  echo "Set CONFIRM_H2O_PAPER_PREFILL_VALIDATION=1 after local tests pass." >&2
  exit 2
fi

echo "CONFIG: ${CONFIG}"
echo "RUN_ID: ${RUN_ID}"
echo "OUTPUT_DIR: ${OUTPUT_DIR}"
echo "SCOPE: model-internal H2O paper-style prefill validation only"
echo "PREFILL_MODE: paper_style_full_prompt"
echo "TARGETED_REVALIDATION: not submitted"
echo "FORMAL_STRICT_NAMES: locked"
echo "STRICT_REPRODUCTION_READY: false"

srun --exclusive -N1 -n1 --gres=gpu:1 --cpus-per-task=4 \
  python -m scripts.run_h2o_paper_prefill_validation \
    --config "${CONFIG}" --run-id "${RUN_ID}" --output-dir "${OUTPUT_DIR}"

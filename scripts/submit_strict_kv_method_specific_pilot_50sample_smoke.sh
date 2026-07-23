#!/bin/bash
#SBATCH --job-name=strict_kv_pilot_smoke
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=04:00:00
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
RUN_ID="${RUN_ID:-$(date +%Y%m%d%H%M%S)}"
OUTPUT_ROOT="$(grep -m1 "^output_root:" "${CONFIG}" | cut -d":" -f2- | xargs)"
OUTPUT_DIR="${OUTPUT_DIR:-${OUTPUT_ROOT}_smoke_${RUN_ID}}"

if [ "${CONFIRM_STRICT_KV_PILOT_SMOKE:-0}" != "1" ]; then
  echo "Set CONFIRM_STRICT_KV_PILOT_SMOKE=1 after local tests pass." >&2
  exit 2
fi

echo "CONFIG: ${CONFIG}"
echo "OUTPUT_DIR: ${OUTPUT_DIR}"
echo "MANIFEST: configs/kv_strict/manifests/method_specific_pilot_50sample.json"
echo "MANIFEST_HASH: dd4783b362a14797395ab4d74abed0a1dcbf694417cf08371c3c9fd0e3eab273"
echo "SCOPE: LaMP-2 / rag / first two manifest samples / 14 core model runs"
echo "BUDGETS: 96, 192, 384"
echo "H2O_PREFILL_MODE: paper_style_full_prompt"
echo "FORMAL_PILOT_ARRAY: not submitted"
echo "FORMAL_STRICT_NAMES: locked"
echo "STRICT_REPRODUCTION_READY: false"

python -m scripts.run_strict_kv_method_specific_pilot_50sample   --config "${CONFIG}" --stage preflight --output-dir "${OUTPUT_DIR}"

srun --exclusive -N1 -n1 --gres=gpu:1 --cpus-per-task=4   python -m scripts.run_strict_kv_method_specific_pilot_50sample     --config "${CONFIG}" --stage smoke --output-dir "${OUTPUT_DIR}"

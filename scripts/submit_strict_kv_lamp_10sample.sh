#!/bin/bash
#SBATCH --job-name=strict_kv_lamp_10sample
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/strict_kv/%x_%j.out
#SBATCH --error=logs/strict_kv/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs/strict_kv outputs
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

if [ -f /opt/anaconda3/etc/profile.d/conda.sh ]; then
  source /opt/anaconda3/etc/profile.d/conda.sh
  conda activate "${CONDA_ENV:-lamp}"
fi

CONFIG="${CONFIG:-configs/kv_strict/strict_kv_lamp_10sample.yaml}"
STAGE="${STAGE:-dry-run}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d%H%M)}"
OUTPUT_ROOT="$(grep -m1 "^output_root:" "${CONFIG}" | cut -d":" -f2 | tr -d " ")"
OUTPUT_DIR="${OUTPUT_ROOT}_${RUN_ID}"

case "${STAGE}" in
  dry-run|smoke|sanity) ;;
  *) echo "Unsupported STAGE=${STAGE}; use dry-run, smoke, or sanity" >&2; exit 2 ;;
esac

if [ "${STAGE}" = "sanity" ] && [ "${CONFIRM_10SAMPLE_SANITY:-0}" != "1" ]; then
  echo "Stage C requires CONFIRM_10SAMPLE_SANITY=1 after reviewing smoke output." >&2
  exit 2
fi

echo "CONFIG: ${CONFIG}"
echo "STAGE: ${STAGE}"
echo "RUN_ID: ${RUN_ID}"
echo "OUTPUT_DIR: ${OUTPUT_DIR}"
echo "SCOPE: strict KV 10-sample LaMP sanity gate"
echo "FORMAL_STRICT_NAMES: locked"
echo "FROZEN_SDPA_DIRECT_COMPRESSION_REFERENCE: disabled"

ARGS=(--config "${CONFIG}" --stage "${STAGE}" --run-id "${RUN_ID}" --output-dir "${OUTPUT_DIR}")
if [ "${RESUME:-0}" = "1" ]; then
  ARGS+=(--resume)
fi

srun --exclusive -N1 -n1 python -m scripts.run_strict_kv_lamp_10sample "${ARGS[@]}"

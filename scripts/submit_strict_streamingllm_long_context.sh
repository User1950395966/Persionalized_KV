#!/bin/bash
#SBATCH --job-name=strict_streamingllm_long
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

CONFIG="${CONFIG:-configs/kv_strict/strict_streamingllm_long_context.yaml}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d%H%M)}"
OUTPUT_ROOT="$(grep -m1 "^output_root:" "${CONFIG}" | cut -d":" -f2 | tr -d " ")"
OUTPUT_DIR="${OUTPUT_ROOT}_${RUN_ID}"

echo "CONFIG: ${CONFIG}"
echo "RUN_ID: ${RUN_ID}"
echo "OUTPUT_DIR: ${OUTPUT_DIR}"
echo "SCOPE: bounded strict StreamingLLM long-context integrity validation only"
echo "FORMAL_STRICT_NAMES: locked"

srun --exclusive -N1 -n1 python -m scripts.run_strict_streamingllm_long_context --config "${CONFIG}" --run-id "${RUN_ID}" --output-dir "${OUTPUT_DIR}"

#!/bin/bash
#SBATCH --job-name=personalized_ai_sanity
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs outputs
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

if [ -f /opt/anaconda3/etc/profile.d/conda.sh ]; then
  source /opt/anaconda3/etc/profile.d/conda.sh
  conda activate "${CONDA_ENV:-lamp}"
fi

CONFIG="${CONFIG:-configs/personalized_ai/sanity_personalized_ai.yaml}"
RUN_ID="${RUN_ID:-personalized_ai_sanity_$(date +%Y%m%d%H%M)}"
MODE="${MODE:-inference_approx}"
MAX_TARGET_USERS="${MAX_TARGET_USERS:-5}"
MAX_SHARER_USERS="${MAX_SHARER_USERS:-10}"
MAX_ANCHOR_USERS="${MAX_ANCHOR_USERS:-10}"
MAX_SAMPLES="${MAX_SAMPLES:-80}"

echo "Job: ${SLURM_JOB_ID:-NA}"
echo "Node: $(hostname)"
echo "Run ID: ${RUN_ID}"
echo "Config: ${CONFIG}"
echo "Mode: ${MODE}"
echo "Python: $(which python)"
python --version
nvidia-smi || true

srun --exclusive -N1 -n1 python -m scripts.run_personalized_ai \
  --config "${CONFIG}" \
  --run_id "${RUN_ID}" \
  --mode "${MODE}" \
  --max_target_users "${MAX_TARGET_USERS}" \
  --max_sharer_users "${MAX_SHARER_USERS}" \
  --max_anchor_users "${MAX_ANCHOR_USERS}" \
  --max_samples "${MAX_SAMPLES}"

srun --exclusive -N1 -n1 python -m scripts.check_personalized_ai_reproducibility \
  --output_dir "outputs/${RUN_ID}" || true

echo "Personalized AI sanity output: outputs/${RUN_ID}"
ls -lh "outputs/${RUN_ID}"

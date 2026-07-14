#!/bin/bash
#SBATCH --job-name=proper_repro
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=24:00:00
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

CONFIG="${CONFIG:-configs/personalized_ai/proper.yaml}"
RUN_ID="${RUN_ID:-personalized_ai_proper_$(date +%Y%m%d%H%M)}"
MODE="${MODE:-strict_peft}"

srun --exclusive -N1 -n1 python -m scripts.run_personalized_ai \
  --config "${CONFIG}" \
  --run_id "${RUN_ID}" \
  --mode "${MODE}" \
  --methods proper_stage1 proper_stage2 proper_stage3

srun --exclusive -N1 -n1 python -m scripts.check_personalized_ai_reproducibility \
  --output_dir "outputs/${RUN_ID}" || true

echo "PROPER output: outputs/${RUN_ID}"

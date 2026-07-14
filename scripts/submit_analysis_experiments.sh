#!/bin/bash
#SBATCH --job-name=kv_analysis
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

CONFIG="${CONFIG:-configs/profile_length_ablation.yaml}"
RUN_ID="${RUN_ID:-analysis_$(date +%Y%m%d%H%M)}"
MAX_SAMPLES="${MAX_SAMPLES:-100}"
DEBUG_PROMPT_EXAMPLES="${DEBUG_PROMPT_EXAMPLES:-5}"

echo "Job: ${SLURM_JOB_ID:-NA}"
echo "Node: $(hostname)"
echo "Run ID: ${RUN_ID}"
echo "Config: ${CONFIG}"
echo "Max samples: ${MAX_SAMPLES}"
echo "Python: $(which python)"
python --version
nvidia-smi || true

srun --exclusive -N1 -n1 python -m scripts.run_analysis_experiments \
  --config "${CONFIG}" \
  --run_id "${RUN_ID}" \
  --max_samples "${MAX_SAMPLES}" \
  --debug_prompt_examples "${DEBUG_PROMPT_EXAMPLES}"

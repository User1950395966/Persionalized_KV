#!/bin/bash
#SBATCH --job-name=prompt_kv_sanity
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -e
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs outputs
export RUN_ID="${RUN_ID:-$(date +%Y%m%d%H%M)}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

if [ -f /opt/anaconda3/etc/profile.d/conda.sh ]; then
  source /opt/anaconda3/etc/profile.d/conda.sh
  conda activate "${CONDA_ENV:-lamp}"
fi

CONFIG="${CONFIG:-configs/prompt_kv/sanity_prompt_kv.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/prompt_kv_sanity_${RUN_ID}}"

echo "Job: ${SLURM_JOB_ID}"
echo "RUN_ID: ${RUN_ID}"
echo "Node: $(hostname)"
echo "CONFIG: ${CONFIG}"
echo "OUTPUT_DIR: ${OUTPUT_DIR}"

srun --exclusive -N1 -n1 python -m scripts.run_prompt_kv \
  --config "${CONFIG}" \
  --run_id "${RUN_ID}"

srun --exclusive -N1 -n1 python -m scripts.check_prompt_kv_reproducibility \
  --output_dir "${OUTPUT_DIR}"

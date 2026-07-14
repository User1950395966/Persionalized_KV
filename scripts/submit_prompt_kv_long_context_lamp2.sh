#!/bin/bash
#SBATCH --job-name=prompt_kv_long_context_lamp2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/prompt_kv/%x_%j.out
#SBATCH --error=logs/prompt_kv/%x_%j.err

set -e
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs/prompt_kv outputs
export RUN_ID="${RUN_ID:-$(date +%Y%m%d%H%M)}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

if [ -f /opt/anaconda3/etc/profile.d/conda.sh ]; then
  source /opt/anaconda3/etc/profile.d/conda.sh
  conda activate "${CONDA_ENV:-lamp}"
fi

CONFIG="${CONFIG:-configs/prompt_kv/stress_prompt_kv_long_context_lamp2.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/prompt_kv_long_context_lamp2_${RUN_ID}}"

echo "Job: ${SLURM_JOB_ID}"
echo "RUN_ID: ${RUN_ID}"
echo "CONFIG: ${CONFIG}"
echo "OUTPUT_DIR: ${OUTPUT_DIR}"
echo "MODEL: $(grep -m1 '^model:' "${CONFIG}")"
echo "KV_BUDGET: $(grep -m1 '^kv_budget:' "${CONFIG}")"
echo "PROMPT_METHODS:"
sed -n '/^prompt_methods:/,/^$/p' "${CONFIG}"
echo "KV_METHODS:"
sed -n '/^kv_methods:/,/^$/p' "${CONFIG}"

srun --exclusive -N1 -n1 python -m scripts.run_prompt_kv \
  --config "${CONFIG}" \
  --run_id "${RUN_ID}"

srun --exclusive -N1 -n1 python -m scripts.check_prompt_kv_reproducibility \
  --output_dir "${OUTPUT_DIR}"

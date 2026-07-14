#!/bin/bash
#SBATCH --job-name=kv_robustness_v2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=24:00:00
#SBATCH --output=logs/kv_robustness/%x_%j.out
#SBATCH --error=logs/kv_robustness/%x_%j.err

set -e
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs/kv_robustness outputs
export RUN_ID="${RUN_ID:-$(date +%Y%m%d%H%M)}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

if [ -f /opt/anaconda3/etc/profile.d/conda.sh ]; then
  source /opt/anaconda3/etc/profile.d/conda.sh
  conda activate "${CONDA_ENV:-lamp}"
fi

CONFIG="${CONFIG:-configs/kv_robustness/kv_robustness_pilot_v2.yaml}"
OUTPUT_ROOT="$(grep -m1 '^output_root:' "${CONFIG}" | awk '{print $2}')"
OUTPUT_DIR="${OUTPUT_ROOT}_${RUN_ID}"
TASK_ARG="${TASKS:-}"

CMD=(python -m scripts.run_kv_robustness_pilot_v2 --config "${CONFIG}" --run_id "${RUN_ID}")
if [ -n "${TASK_ARG}" ]; then
  CMD+=(--tasks "${TASK_ARG}")
fi
if [ "${RESUME:-0}" = "1" ]; then
  CMD+=(--resume)
fi

echo "PROJECT_ROOT: $(pwd)"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-}"
echo "CONFIG: ${CONFIG}"
echo "RUN_ID: ${RUN_ID}"
echo "OUTPUT_DIR: ${OUTPUT_DIR}"
echo "TASKS_OVERRIDE: ${TASK_ARG:-all}"
echo "KV_POLICIES:"
sed -n '/^kv_policies:/,/^kv:/p' "${CONFIG}" | sed '$d'
echo "KV_CONFIG:"
sed -n '/^kv:/,/^debug_prompt:/p' "${CONFIG}" | sed '$d'

srun --exclusive -N1 -n1 "${CMD[@]}"

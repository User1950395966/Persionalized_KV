#!/bin/bash
#SBATCH --job-name=kv_robustness_v2_submit_tasks
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:20:00
#SBATCH --output=logs/kv_robustness/%x_%j.out
#SBATCH --error=logs/kv_robustness/%x_%j.err

set -e
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs/kv_robustness

CONFIG="${CONFIG:-configs/kv_robustness/kv_robustness_pilot_v2.yaml}"
BASE_RUN_ID="${RUN_ID:-$(date +%Y%m%d%H%M)}"
TASK_LIST="${TASK_LIST:-LaMP-1 LaMP-2 LaMP-3 LaMP-4 LaMP-5 LaMP-7}"

echo "PROJECT_ROOT: $(pwd)"
echo "CONFIG: ${CONFIG}"
echo "BASE_RUN_ID: ${BASE_RUN_ID}"
echo "TASK_LIST: ${TASK_LIST}"
echo "NOTE: task-scoped outputs are recovery diagnostics, not the final merged six-task table."

for TASK in ${TASK_LIST}; do
  SAFE_TASK="$(echo "${TASK}" | tr '-' '_')"
  CHILD_RUN_ID="${BASE_RUN_ID}_${SAFE_TASK}"
  echo "Submitting ${TASK} as RUN_ID=${CHILD_RUN_ID}"
  sbatch --export=ALL,CONFIG="${CONFIG}",RUN_ID="${CHILD_RUN_ID}",TASKS="${TASK}" \
    scripts/submit_kv_robustness_pilot_v2.sh
done

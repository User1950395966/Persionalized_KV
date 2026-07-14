#!/bin/bash
#SBATCH --job-name=proper_prompt_v2_submit_tasks
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:20:00
#SBATCH --output=logs/prompt_baselines/%x_%j.out
#SBATCH --error=logs/prompt_baselines/%x_%j.err

set -e
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs/prompt_baselines

CONFIG="${CONFIG:-configs/prompt_kv/proper_prompt_baselines_fullkv_main_v2.yaml}"
BASE_RUN_ID="${RUN_ID:-$(date +%Y%m%d%H%M)}"
MAX_SAMPLES_ARG="${MAX_SAMPLES:-500}"
TASK_LIST="${TASK_LIST:-LaMP-1 LaMP-2 LaMP-3 LaMP-4 LaMP-5 LaMP-7}"

echo "PROJECT_ROOT: $(pwd)"
echo "CONFIG: ${CONFIG}"
echo "BASE_RUN_ID: ${BASE_RUN_ID}"
echo "TASK_LIST: ${TASK_LIST}"
echo "MAX_SAMPLES: ${MAX_SAMPLES_ARG}"
echo "NOTE: each task receives its own output directory with RUN_ID=<base>_<task>."

for TASK in ${TASK_LIST}; do
  SAFE_TASK="$(echo "${TASK}" | tr '-' '_')"
  CHILD_RUN_ID="${BASE_RUN_ID}_${SAFE_TASK}"
  echo "Submitting ${TASK} as RUN_ID=${CHILD_RUN_ID}"
  sbatch --export=ALL,CONFIG="${CONFIG}",RUN_ID="${CHILD_RUN_ID}",TASKS="${TASK}",MAX_SAMPLES="${MAX_SAMPLES_ARG}" \
    scripts/submit_proper_prompt_baselines_fullkv_main_v2.sh
done

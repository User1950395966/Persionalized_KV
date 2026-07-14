#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
CONFIG="${CONFIG:-configs/prompt_kv/proper_prompt_baselines_fullkv_main.yaml}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d%H%M)}"
MAX_SAMPLES="${MAX_SAMPLES:-}"
TASKS=(LaMP-1 LaMP-2 LaMP-3 LaMP-4 LaMP-5 LaMP-7)
mkdir -p logs/prompt_baselines

echo "PROJECT_ROOT: $(pwd)"
echo "CONFIG: ${CONFIG}"
echo "RUN_ID: ${RUN_ID}"
echo "OUTPUT_ROOT: $(grep -m1 '^output_root:' "${CONFIG}" | awk '{print $2}')_${RUN_ID}"
echo "TASKS: ${TASKS[*]}"
echo "MAX_SAMPLES_OVERRIDE: ${MAX_SAMPLES:-config}"
echo "SUBMIT_MODE: by_task"

for task in "${TASKS[@]}"; do
  TASK_RUN_ID="${RUN_ID}_${task}"
  echo "Submitting ${task} as RUN_ID=${TASK_RUN_ID}"
  if [ -n "${MAX_SAMPLES}" ]; then
    sbatch --export=ALL,CONFIG="${CONFIG}",RUN_ID="${TASK_RUN_ID}",TASKS="${task}",MAX_SAMPLES="${MAX_SAMPLES}",RESUME=1 scripts/submit_proper_prompt_baselines_fullkv_main.sh
  else
    sbatch --export=ALL,CONFIG="${CONFIG}",RUN_ID="${TASK_RUN_ID}",TASKS="${task}",RESUME=1 scripts/submit_proper_prompt_baselines_fullkv_main.sh
  fi
done

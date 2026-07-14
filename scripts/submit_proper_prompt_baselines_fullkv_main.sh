#!/bin/bash
#SBATCH --job-name=proper_prompt_fullkv_main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=24:00:00
#SBATCH --output=logs/prompt_baselines/%x_%j.out
#SBATCH --error=logs/prompt_baselines/%x_%j.err

set -e
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs/prompt_baselines outputs
export RUN_ID="${RUN_ID:-$(date +%Y%m%d%H%M)}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

if [ -f /opt/anaconda3/etc/profile.d/conda.sh ]; then
  source /opt/anaconda3/etc/profile.d/conda.sh
  conda activate "${CONDA_ENV:-lamp}"
fi

CONFIG="${CONFIG:-configs/prompt_kv/proper_prompt_baselines_fullkv_main.yaml}"
OUTPUT_ROOT="$(grep -m1 '^output_root:' "${CONFIG}" | awk '{print $2}')"
OUTPUT_DIR="${OUTPUT_ROOT}_${RUN_ID}"
MODEL_PATH="$(grep -m1 '^model:' "${CONFIG}" | awk '{print $2}')"
TASK_ARG="${TASKS:-}"
MAX_SAMPLES_ARG="${MAX_SAMPLES:-}"

CMD=(python -m scripts.run_proper_prompt_baselines_fullkv_main --config "${CONFIG}" --run_id "${RUN_ID}")
if [ -n "${TASK_ARG}" ]; then
  CMD+=(--tasks "${TASK_ARG}")
fi
if [ -n "${MAX_SAMPLES_ARG}" ]; then
  CMD+=(--max_samples "${MAX_SAMPLES_ARG}")
fi
if [ "${RESUME:-0}" = "1" ]; then
  CMD+=(--resume)
fi

CHECK_CMD=(python -m scripts.check_prompt_kv_reproducibility --output_dir "${OUTPUT_DIR}" --audit_dir "outputs/data_audit/lamp_schema_audit_202607061803" --json_output "${OUTPUT_DIR}/reproducibility_check.json" --md_output "${OUTPUT_DIR}/reproducibility_check.md" --update_manifest)

echo "PROJECT_ROOT: $(pwd)"
echo "CONFIG: ${CONFIG}"
echo "RUN_ID: ${RUN_ID}"
echo "OUTPUT_DIR: ${OUTPUT_DIR}"
echo "TASKS_OVERRIDE: ${TASK_ARG:-all}"
echo "MAX_SAMPLES_OVERRIDE: ${MAX_SAMPLES_ARG:-config}"
echo "TASKS:"
sed -n '/^tasks:/,/^split:/p' "${CONFIG}" | sed '$d'
echo "PROMPT_METHODS:"
sed -n '/^prompt_methods:/,/^kv_methods:/p' "${CONFIG}" | sed '$d'
echo "KV_METHODS:"
sed -n '/^kv_methods:/,/^icl_k:/p' "${CONFIG}" | sed '$d'
echo "MODEL_PATH: ${MODEL_PATH}"
echo "MAX_SAMPLES_CONFIG: $(grep -m1 '^max_samples:' "${CONFIG}")"
echo "SEED: $(grep -m1 '^seed:' "${CONFIG}")"
echo "TIMESTAMP: $(date '+%Y-%m-%d %H:%M:%S')"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-}"

srun --exclusive -N1 -n1 "${CMD[@]}"
srun --exclusive -N1 -n1 "${CHECK_CMD[@]}"

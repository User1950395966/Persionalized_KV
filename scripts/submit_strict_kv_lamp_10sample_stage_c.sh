#!/bin/bash
# Server B submission entrypoint for Stage C 10-sample LaMP sanity.
# One batch job owns both GPUs. Task shards run in pairs as exclusive Slurm
# steps, which preserves the server rule of one running job per user.
#SBATCH --job-name=strict_kv_lamp10c
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/strict_kv/%x_%j.out
#SBATCH --error=logs/strict_kv/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs/strict_kv outputs
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Server B requires the user's preinstalled miniconda rather than a shared
# Anaconda installation. Fail before allocating model work if it is absent.
CONDA_ROOT="${CONDA_ROOT:-${HOME}/miniconda}"
if [ ! -f "${CONDA_ROOT}/etc/profile.d/conda.sh" ]; then
  echo "Server B miniconda is unavailable: ${CONDA_ROOT}/etc/profile.d/conda.sh" >&2
  exit 2
fi
source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-lamp}"

CONFIG="${CONFIG:-configs/kv_strict/strict_kv_lamp_10sample_stage_c.yaml}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d%H%M)}"
TASK_INDICES="${TASK_INDICES:-0 1 2 3}"
if [ "${CONFIRM_STAGE_C:-0}" != "1" ]; then
  echo "Stage C requires CONFIRM_STAGE_C=1 after a passing static preflight." >&2
  exit 2
fi
if [ "${RESUME:-0}" != "0" ]; then
  echo "Stage C resume is disabled to prevent mixing prior Stage A/B outputs." >&2
  exit 2
fi

TASKS=(LaMP-1 LaMP-2 LaMP-3 LaMP-4 LaMP-5 LaMP-7)
METHODS=(no_profile rag proper_style_pag)
OUTPUT_ROOT="$(grep -m1 "^output_root:" "${CONFIG}" | cut -d":" -f2 | tr -d " ")"
OUTPUT_DIR="${OUTPUT_ROOT}_${RUN_ID}"

declare -a TASK_INDEX_LIST=()
declare -A SEEN_TASK_INDICES=()
for TASK_INDEX in ${TASK_INDICES}; do
  if ! [[ "${TASK_INDEX}" =~ ^[0-9]+$ ]] || [ "${TASK_INDEX}" -ge "${#TASKS[@]}" ]; then
    echo "Invalid task index: ${TASK_INDEX}" >&2
    exit 2
  fi
  if [ -n "${SEEN_TASK_INDICES[${TASK_INDEX}]:-}" ]; then
    echo "Duplicate task index: ${TASK_INDEX}" >&2
    exit 2
  fi
  SEEN_TASK_INDICES[${TASK_INDEX}]=1
  TASK_INDEX_LIST+=("${TASK_INDEX}")
done
if [ "${#TASK_INDEX_LIST[@]}" -eq 0 ]; then
  echo "TASK_INDICES must contain at least one task index." >&2
  exit 2
fi

echo "CONFIG: ${CONFIG}"
echo "STAGE: sanity"
echo "RUN_ID: ${RUN_ID}"
echo "SERVER: B"
echo "TASK_INDICES: ${TASK_INDICES}"
echo "TASKS: ${TASK_INDEX_LIST[*]}"
echo "OUTPUT_DIR: ${OUTPUT_DIR}"
echo "SCOPE: each task runs 3 prompt-method shards, each 10 locked samples x 3 strict policies"
echo "FORMAL_STRICT_NAMES: locked"
echo "FROZEN_SDPA_DIRECT_COMPRESSION_REFERENCE: disabled"

run_task() {
  local task_index="$1"
  local task="${TASKS[${task_index}]}"
  local method
  for method in "${METHODS[@]}"; do
    local shard_dir="${OUTPUT_DIR}/shards/${task}/${method}"
    mkdir -p "${shard_dir}"
    echo "SHARD: ${task}/${method}"
    echo "SHARD_DIR: ${shard_dir}"
    # Slurm binds each step to one of this job's two allocated GPUs. Do not
    # set CUDA_VISIBLE_DEVICES manually, so the scheduler remains authoritative.
    srun --exclusive -N1 -n1 --gres=gpu:1 --cpus-per-task=4 \
      python -m scripts.run_strict_kv_lamp_10sample \
        --config "${CONFIG}" \
        --stage sanity \
        --run-id "${RUN_ID}" \
        --output-dir "${shard_dir}" \
        --task-filter "${task}" \
        --prompt-method-filter "${method}"
  done
}

# At most two model workers execute concurrently, one per allocated GPU. The
# outer Slurm allocation is still one job, respecting Server B's user limit.
declare -a PIDS=()
overall_status=0
for TASK_INDEX in "${TASK_INDEX_LIST[@]}"; do
  run_task "${TASK_INDEX}" &
  PIDS+=("$!")
  if [ "${#PIDS[@]}" -eq 2 ]; then
    for pid in "${PIDS[@]}"; do
      if ! wait "${pid}"; then
        overall_status=1
      fi
    done
    PIDS=()
    if [ "${overall_status}" -ne 0 ]; then
      echo "A Stage C task shard failed; stopping before the next pair." >&2
      exit "${overall_status}"
    fi
  fi
done
for pid in "${PIDS[@]}"; do
  if ! wait "${pid}"; then
    overall_status=1
  fi
done
exit "${overall_status}"

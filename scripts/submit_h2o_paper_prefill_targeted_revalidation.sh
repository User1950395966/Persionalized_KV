#!/bin/bash
# One Slurm allocation owns two GPUs and runs two disjoint locked-context shards.
#SBATCH --job-name=h2o_prefill_targeted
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

CONDA_ROOT="${CONDA_ROOT:-/opt/anaconda3}"
if [ ! -f "${CONDA_ROOT}/etc/profile.d/conda.sh" ]; then
  echo "Conda environment is unavailable: ${CONDA_ROOT}" >&2
  exit 2
fi
source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-lamp}"

CONFIG="${CONFIG:-configs/kv_strict/h2o_paper_prefill_targeted_revalidation.yaml}"
: "${MODEL_PATH:?Set MODEL_PATH to the local Qwen model directory}"
: "${STRICT_KV_STAGE_C_ROOT:?Set STRICT_KV_STAGE_C_ROOT to the local Stage C output}"
: "${STRICT_KV_DIAGNOSTIC_MANIFEST:?Set STRICT_KV_DIAGNOSTIC_MANIFEST to the local diagnostic manifest}"
: "${STRICT_KV_DIAGNOSTIC_RESULTS:?Set STRICT_KV_DIAGNOSTIC_RESULTS to the local diagnostic results JSONL}"
: "${H2O_PAPER_PREFILL_VALIDATION_REPORT:?Set H2O_PAPER_PREFILL_VALIDATION_REPORT to the local validation JSON}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d%H%M)}"
OUTPUT_ROOT="$(grep -m1 '^output_root:' "${CONFIG}" | cut -d':' -f2- | xargs)"
OUTPUT_DIR="${OUTPUT_DIR:-${OUTPUT_ROOT}_${RUN_ID}}"
NUM_SHARDS=2

if [ "${CONFIRM_H2O_TARGETED_REVALIDATION:-0}" != "1" ]; then
  echo "Set CONFIRM_H2O_TARGETED_REVALIDATION=1 after local preflight passes." >&2
  exit 2
fi

echo "CONFIG: ${CONFIG}"
echo "RUN_ID: ${RUN_ID}"
echo "OUTPUT_DIR: ${OUTPUT_DIR}"
echo "MANIFEST: ${STRICT_KV_DIAGNOSTIC_MANIFEST}"
echo "MANIFEST_HASH: verified during preflight"
echo "SCOPE: 12 locked contexts; 4 budgets; 108 core model runs"
echo "H2O_PREFILL_MODE: paper_style_full_prompt"
echo "INSTRUCTION_ORACLE_RUNS: 0"
echo "PHASE_SEPARATION_RUNS: 0"
echo "FORMAL_STRICT_NAMES: locked"
echo "STRICT_REPRODUCTION_READY: false"

python -m scripts.run_h2o_paper_prefill_targeted_revalidation \
  --config "${CONFIG}" --output-dir "${OUTPUT_DIR}" --preflight-only

declare -a PIDS=()
for SHARD_ID in 0 1; do
  srun --exclusive -N1 -n1 --gres=gpu:1 --cpus-per-task=4 \
    python -m scripts.run_h2o_paper_prefill_targeted_revalidation \
      --config "${CONFIG}" --output-dir "${OUTPUT_DIR}" \
      --shard-id "${SHARD_ID}" --num-shards "${NUM_SHARDS}" &
  PIDS+=("$!")
done

status=0
for pid in "${PIDS[@]}"; do
  if ! wait "${pid}"; then
    status=1
  fi
done
if [ "${status}" -ne 0 ]; then
  echo "At least one targeted shard failed; merge is blocked." >&2
  exit "${status}"
fi

python -m scripts.run_h2o_paper_prefill_targeted_revalidation \
  --config "${CONFIG}" --output-dir "${OUTPUT_DIR}" \
  --num-shards "${NUM_SHARDS}" --merge-only

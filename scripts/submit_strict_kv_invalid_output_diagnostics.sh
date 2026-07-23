#!/bin/bash
# Server B: one Slurm allocation owns both GPUs and runs two disjoint shards.
#SBATCH --job-name=strict_kv_diag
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

CONFIG="${CONFIG:-configs/kv_strict/strict_kv_invalid_output_diagnostics.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-$(grep -m1 '^output_dir:' "${CONFIG}" | cut -d':' -f2- | xargs)}"
if [ "${CONFIRM_STRICT_KV_DIAGNOSTIC:-0}" != "1" ]; then
  echo "Set CONFIRM_STRICT_KV_DIAGNOSTIC=1 after static diagnosis and tests pass." >&2
  exit 2
fi

echo "CONFIG: ${CONFIG}"
echo "OUTPUT_DIR: ${OUTPUT_DIR}"
echo "SERVER: B"
echo "GPU_WORKERS: 2"
echo "SCOPE: 12 locked contexts; budget/oracle/prefill-decode diagnostics only"
echo "FORMAL_STRICT_NAMES: locked"
echo "STRICT_REPRODUCTION_READY: false"

declare -a PIDS=()
for SHARD_ID in 0 1; do
  srun --exclusive -N1 -n1 --gres=gpu:1 --cpus-per-task=4 \
    python -m scripts.run_strict_kv_invalid_output_diagnostics \
      --config "${CONFIG}" --output-dir "${OUTPUT_DIR}" \
      --shard-id "${SHARD_ID}" --num-shards 2 &
  PIDS+=("$!")
done

status=0
for pid in "${PIDS[@]}"; do
  if ! wait "${pid}"; then
    status=1
  fi
done
if [ "${status}" -ne 0 ]; then
  echo "At least one diagnostic shard failed; merge is blocked." >&2
  exit "${status}"
fi

python -m scripts.run_strict_kv_invalid_output_diagnostics \
  --config "${CONFIG}" --output-dir "${OUTPUT_DIR}" \
  --num-shards 2 --merge-only

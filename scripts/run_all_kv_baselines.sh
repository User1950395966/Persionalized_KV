#!/bin/bash
set -e
CONFIG="${CONFIG:-configs/exp_first_round.yaml}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d%H%M)}"
export RUN_ID

# First-round anchor/compression comparison. Do not add new methods here.
EXPERIMENTS=(
  "no_profile full_kv"
  "full_profile full_kv"
  "full_profile window_kv"
  "full_profile streamingllm_approx"
  "full_profile h2o_shared"
)

for SPEC in "${EXPERIMENTS[@]}"; do
  SELECTOR="${SPEC%% *}"
  METHOD="${SPEC##* }"
  echo "===== Running selector=${SELECTOR} kv_method=${METHOD} RUN_ID=${RUN_ID} ====="
  srun --exclusive -N1 -n1 \
    python -m src.evaluation.lamp_eval \
      --config "${CONFIG}" \
      --selector "${SELECTOR}" \
      --method "${METHOD}" \
      --run_id "${RUN_ID}"
done

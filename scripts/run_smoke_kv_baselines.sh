#!/bin/bash
set -e
CONFIG="${CONFIG:-configs/lamp_kv_smoke.yaml}"
METHODS=("full_kv" "window_kv" "streamingllm_approx" "h2o_shared")
RUN_ID="${RUN_ID:-$(date +%Y%m%d%H%M)}"
export RUN_ID
for METHOD in "${METHODS[@]}"; do
  srun --exclusive -N1 -n1 python -m src.evaluation.lamp_eval --config "${CONFIG}" --method "${METHOD}" --run_id "${RUN_ID}"
done

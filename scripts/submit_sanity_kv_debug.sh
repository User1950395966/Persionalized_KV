#!/bin/bash
#SBATCH --job-name=sanity_kv_debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs outputs/debug
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

if [ -f /opt/anaconda3/etc/profile.d/conda.sh ]; then
  source /opt/anaconda3/etc/profile.d/conda.sh
  conda activate "${CONDA_ENV:-lamp}"
fi

CONFIG="${CONFIG:-configs/exp_first_round.yaml}"
RUN_ID="${RUN_ID:-sanity_$(date +%Y%m%d%H%M)}"
MAX_SAMPLES="${MAX_SAMPLES:-20}"
DEBUG_PROMPT_EXAMPLES="${DEBUG_PROMPT_EXAMPLES:-5}"
export RUN_ID

echo "Job: ${SLURM_JOB_ID:-NA}"
echo "Node: $(hostname)"
echo "Run ID: ${RUN_ID}"
echo "Config: ${CONFIG}"
echo "Max samples: ${MAX_SAMPLES}"
echo "Python: $(which python)"
python --version
nvidia-smi || true

# Refresh required debug artifacts before the sanity run.
srun --exclusive -N1 -n1 python -m src.debug.check_qwen_attention   --config "${CONFIG}"   --output outputs/debug/qwen_attention_shapes.json

srun --exclusive -N1 -n1 python -m src.debug.check_h2o   --config "${CONFIG}"   --kv_budget "${H2O_DEBUG_BUDGET:-64}"   --max_steps "${H2O_DEBUG_STEPS:-8}"   --json_output outputs/debug/h2o_debug.json   --log_output outputs/debug/h2o_debug.log

srun --exclusive -N1 -n1 python -m scripts.check_run_readiness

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
  srun --exclusive -N1 -n1 python -m src.evaluation.lamp_eval     --config "${CONFIG}"     --selector "${SELECTOR}"     --method "${METHOD}"     --run_id "${RUN_ID}"     --max_samples "${MAX_SAMPLES}"     --debug_prompt_examples "${DEBUG_PROMPT_EXAMPLES}"
done

if [ -f "outputs/${RUN_ID}/streamingllm_debug.json" ]; then
  cp "outputs/${RUN_ID}/streamingllm_debug.json" outputs/debug/streamingllm_debug.json
fi
if [ -f "outputs/${RUN_ID}/h2o_debug.json" ]; then
  cp "outputs/${RUN_ID}/h2o_debug.json" outputs/debug/h2o_sanity_debug.json
fi

echo "Sanity output: outputs/${RUN_ID}"
ls -lh "outputs/${RUN_ID}"

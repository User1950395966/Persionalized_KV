#!/bin/bash
#SBATCH --job-name=kv_robustness_v2_fix
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=24:00:00
#SBATCH --output=logs/kv_robustness/%x_%j.out
#SBATCH --error=logs/kv_robustness/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs/kv_robustness outputs
export RUN_ID="${RUN_ID:-$(date +%Y%m%d%H%M)}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

if [ -f /opt/anaconda3/etc/profile.d/conda.sh ]; then
  source /opt/anaconda3/etc/profile.d/conda.sh
  conda activate "${CONDA_ENV:-lamp}"
fi

CONFIG="${CONFIG:-configs/kv_robustness/kv_robustness_pilot_v2_fix.yaml}"
OUTPUT_ROOT="$(grep -m1 '^output_root:' "${CONFIG}" | awk '{print $2}')"
OUTPUT_DIR="${OUTPUT_ROOT}_${RUN_ID}"
CMD=(python -m scripts.run_kv_robustness_pilot_v2_fix --config "${CONFIG}" --run_id "${RUN_ID}")
if [ "${RESUME:-0}" = "1" ]; then
  CMD+=(--resume)
fi

echo "PROJECT_ROOT: $(pwd)"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-}"
echo "CONFIG: ${CONFIG}"
echo "RUN_ID: ${RUN_ID}"
echo "OUTPUT_DIR: ${OUTPUT_DIR}"
echo "LEGACY_OUTPUT: $(grep -m1 '^legacy_pilot_output_dir:' "${CONFIG}" | awk '{print $2}')"
echo "EAGER_BACKEND: $(grep -m1 '^eager_attn_implementation:' "${CONFIG}" | awk '{print $2}')"
echo "RERUN_SCOPE: 30 full_kv eager calibration combinations + 30 h2o_shared eager combinations"
echo "REUSED_SCOPE: 30 full_kv and 30 streamingllm_approx combinations from job 4408"

srun --exclusive -N1 -n1 "${CMD[@]}"

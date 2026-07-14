#!/bin/bash
#SBATCH --job-name=lamp_data_audit
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/data_audit/%x_%j.out
#SBATCH --error=logs/data_audit/%x_%j.err

set -e
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs/data_audit outputs/data_audit
export RUN_ID="${RUN_ID:-$(date +%Y%m%d%H%M)}"

if [ -f /opt/anaconda3/etc/profile.d/conda.sh ]; then
  source /opt/anaconda3/etc/profile.d/conda.sh
  conda activate "${CONDA_ENV:-lamp}"
fi

CONFIG="${CONFIG:-configs/data_audit/lamp_data_audit.yaml}"
DATA_PATH="$(grep -m1 '^data_root:' "${CONFIG}" | awk '{print $2}')"
OUTPUT_ROOT="$(grep -m1 '^output_root:' "${CONFIG}" | awk '{print $2}')"
RUN_NAME="$(grep -m1 '^run_name:' "${CONFIG}" | awk '{print $2}')"
OUTPUT_DIR="${OUTPUT_ROOT}/${RUN_NAME}_${RUN_ID}"

echo "PROJECT_ROOT: $(pwd)"
echo "CONFIG: ${CONFIG}"
echo "DATA_PATH: ${DATA_PATH}"
echo "TASKS:"
sed -n '/^tasks:/,/^split:/p' "${CONFIG}"
echo "SPLIT: $(grep -m1 '^split:' "${CONFIG}")"
echo "MAX_AUDIT_SAMPLES: $(grep -m1 '^max_samples_per_task:' "${CONFIG}")"
echo "OUTPUT_DIR: ${OUTPUT_DIR}"
echo "RUN_ID: ${RUN_ID}"
echo "TIMESTAMP: $(date '+%Y-%m-%d %H:%M:%S')"

srun --exclusive -N1 -n1 python -m scripts.run_lamp_data_audit   --config "${CONFIG}"   --run_id "${RUN_ID}"

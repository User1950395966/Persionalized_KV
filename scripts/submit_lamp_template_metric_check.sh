#!/bin/bash
#SBATCH --job-name=lamp_template_metric_check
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

AUDIT_DIR="${AUDIT_DIR:?Set AUDIT_DIR to a completed lamp_schema_audit output directory}"
DATA_ROOT="${DATA_ROOT:?Set DATA_ROOT to the local LaMP dataset directory}"
SPLIT="${SPLIT:-dev}"
SPLIT_TYPE="${SPLIT_TYPE:-user}"
MAX_SAMPLES="${MAX_SAMPLES:-20}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/data_audit}"
RUN_NAME="${RUN_NAME:-lamp_template_metric_check}"
OUTPUT_DIR="${OUTPUT_ROOT}/${RUN_NAME}_${RUN_ID}"

echo "PROJECT_ROOT: $(pwd)"
echo "AUDIT_DIR: ${AUDIT_DIR}"
echo "DATA_ROOT: ${DATA_ROOT}"
echo "TASKS: LaMP-1 LaMP-2 LaMP-3 LaMP-4 LaMP-5 LaMP-7"
echo "SPLIT: ${SPLIT}"
echo "SPLIT_TYPE: ${SPLIT_TYPE}"
echo "MAX_SAMPLES: ${MAX_SAMPLES}"
echo "OUTPUT_DIR: ${OUTPUT_DIR}"
echo "RUN_ID: ${RUN_ID}"
echo "TIMESTAMP: $(date '+%Y-%m-%d %H:%M:%S')"

srun --exclusive -N1 -n1 python -m scripts.run_lamp_template_metric_check \
  --audit_dir "${AUDIT_DIR}" \
  --data_root "${DATA_ROOT}" \
  --split "${SPLIT}" \
  --split_type "${SPLIT_TYPE}" \
  --max_samples "${MAX_SAMPLES}" \
  --output_root "${OUTPUT_ROOT}" \
  --run_name "${RUN_NAME}" \
  --run_id "${RUN_ID}"

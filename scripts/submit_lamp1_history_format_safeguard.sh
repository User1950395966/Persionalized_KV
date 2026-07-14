#!/bin/bash
#SBATCH --job-name=lamp1_history_safeguard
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

CONFIG="${CONFIG:-configs/data_audit/lamp1_history_format_safeguard.yaml}"
OUTPUT_ROOT="$(grep -m1 '^output_root:' "${CONFIG}" | awk '{print $2}')"
RUN_NAME="$(grep -m1 '^run_name:' "${CONFIG}" | awk '{print $2}')"
OUTPUT_DIR="${OUTPUT_ROOT}/${RUN_NAME}_${RUN_ID}"

echo "PROJECT_ROOT: $(pwd)"
echo "CONFIG: ${CONFIG}"
echo "RUN_ID: ${RUN_ID}"
echo "OUTPUT_DIR: ${OUTPUT_DIR}"
echo "TASK: $(grep -m1 '^task:' "${CONFIG}")"
echo "PROMPT_METHODS:"
sed -n '/^prompt_methods:/,/^[a-zA-Z_].*:/p' "${CONFIG}" | sed '$d'
echo "MAX_SAMPLES: $(grep -m1 '^max_samples:' "${CONFIG}")"
echo "TIMESTAMP: $(date '+%Y-%m-%d %H:%M:%S')"

srun --exclusive -N1 -n1 python -m scripts.run_lamp1_history_format_safeguard   --config "${CONFIG}"   --run_id "${RUN_ID}"

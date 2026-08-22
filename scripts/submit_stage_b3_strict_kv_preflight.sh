#!/bin/bash
#SBATCH --job-name=stage_b3_kv_preflight
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=23:30:00
#SBATCH --output=__STAGE_B3_OUTPUT_ROOT__/logs/%x_%j.out
#SBATCH --error=__STAGE_B3_OUTPUT_ROOT__/logs/%x_%j.err

set -euo pipefail

readonly OUTPUT_ROOT="__STAGE_B3_OUTPUT_ROOT__"
cd "/home/xiaopli2/rzh/model_lamp"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONUNBUFFERED=1

readonly CONDA_ROOT="/opt/anaconda3"
if [ ! -f "${CONDA_ROOT}/etc/profile.d/conda.sh" ]; then
  echo "Conda environment is unavailable: ${CONDA_ROOT}" >&2
  exit 2
fi
source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate lamp

test -f "${OUTPUT_ROOT}/runtime_contract/runtime_manifest_sha256.json"
test -f "${OUTPUT_ROOT}/tests/pre_submission_test_report.json"

echo "STAGE_B3_OUTPUT_ROOT=${OUTPUT_ROOT}"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-unknown}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "PROTOCOL_MATRIX=60_LOGICAL_UNITS_X_3_CONDITIONS"
echo "SHARED_PREFILL=off"
echo "H2O_PREFILL_MODE=paper_style_full_prompt"

python -m scripts.run_stage_b3_strict_kv_preflight \
  --output-root "${OUTPUT_ROOT}" \
  --workers 2 \
  --resume \
  --heartbeat-seconds 30 \
  --shared-prefill off

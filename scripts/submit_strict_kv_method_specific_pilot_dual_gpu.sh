#!/bin/bash
#SBATCH --job-name=strict_kv_pilot_50_dual
#SBATCH --array=0-3%1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=23:30:00
#SBATCH --output=logs/strict_kv/%x_%A_%a.out
#SBATCH --error=logs/strict_kv/%x_%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs/strict_kv
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

CONDA_ROOT="${CONDA_ROOT:-/opt/anaconda3}"
if [ ! -f "${CONDA_ROOT}/etc/profile.d/conda.sh" ]; then
  echo "Conda environment is unavailable: ${CONDA_ROOT}" >&2
  exit 2
fi
source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-lamp}"

CONFIG="${CONFIG:-configs/kv_strict/strict_kv_method_specific_pilot_50sample.yaml}"
: "${PILOT_OUTPUT_DIR:?PILOT_OUTPUT_DIR must name the prepared new formal pilot root}"
export DATA_ROOT="/home/xiaopli2/rzh/data"
export STRICT_KV_METHOD_SPECIFIC_PILOT_50SAMPLE_MANIFEST="configs/kv_strict/manifests/method_specific_pilot_50sample.json"
export FROZEN_V2_REFERENCE_ROOT="outputs/proper_prompt_baselines_fullkv_main_v2_202607101101"
export STRICT_KV_STAGE_C_ROOT="outputs/strict_kv_lamp_10sample_stage_c_202607161142"
export STRICT_KV_LAMP_10SAMPLE_MANIFEST="configs/kv_strict/manifests/lamp_10sample_manifest.json"
export H2O_TARGETED_REVALIDATION_ROOT="outputs/h2o_paper_prefill_targeted_revalidation_20260720151403"
export H2O_PAPER_PREFILL_VALIDATION_ROOT="outputs/h2o_paper_prefill_validation_20260720122553"
export MODEL_PATH="/home/xiaopli2/models/Qwen2.5-7B-Instruct"
if [ ! -d "${DATA_ROOT}" ]; then
  echo "LaMP DATA_ROOT is unavailable: ${DATA_ROOT}" >&2
  exit 2
fi
: "${SMOKE_REPORT:?SMOKE_REPORT must identify the passing dual-GPU engineering smoke report}"
if [ ! -d "${PILOT_OUTPUT_DIR}" ]; then
  echo "prepared formal output directory is unavailable: ${PILOT_OUTPUT_DIR}" >&2
  exit 2
fi
if [ ! -f "${SMOKE_REPORT}" ]; then
  echo "passing dual-GPU smoke report is unavailable: ${SMOKE_REPORT}" >&2
  exit 2
fi
if [ "${CONFIRM_STRICT_KV_METHOD_SPECIFIC_DUAL_GPU_PILOT:-0}" != "1" ]; then
  echo "Set CONFIRM_STRICT_KV_METHOD_SPECIFIC_DUAL_GPU_PILOT=1 after reviewing preflight." >&2
  exit 2
fi
: "${STRICT_KV_ALLOWED_ARRAY_INDICES:?Set STRICT_KV_ALLOWED_ARRAY_INDICES to the authorized colon-delimited batch index set}"
case ":${STRICT_KV_ALLOWED_ARRAY_INDICES}:" in
  *":${SLURM_ARRAY_TASK_ID:-}:"*) ;;
  *)
    echo "Array index ${SLURM_ARRAY_TASK_ID:-unset} is not authorized for this submission; allowed=${STRICT_KV_ALLOWED_ARRAY_INDICES}" >&2
    exit 2
    ;;
esac

: "${STRICT_KV_ALLOWED_GPU_IDS:?Set STRICT_KV_ALLOWED_GPU_IDS to a colon-delimited idle GPU index set}"
IFS=',' read -r -a allocated_gpus <<< "${CUDA_VISIBLE_DEVICES:-}"
if [ "${#allocated_gpus[@]}" -ne 2 ] || [ -z "${allocated_gpus[0]:-}" ] || [ -z "${allocated_gpus[1]:-}" ]; then
  echo "Expected exactly two Slurm-assigned GPUs; received ${CUDA_VISIBLE_DEVICES:-unset}" >&2
  exit 78
fi
if [ "${allocated_gpus[0]}" = "${allocated_gpus[1]}" ]; then
  echo "Slurm assigned duplicate GPU indices: ${CUDA_VISIBLE_DEVICES}" >&2
  exit 78
fi
for gpu in "${allocated_gpus[@]}"; do
  case ":${STRICT_KV_ALLOWED_GPU_IDS}:" in
    *":${gpu}:"*) ;;
    *)
      echo "Slurm GPU allocation ${CUDA_VISIBLE_DEVICES} includes disallowed GPU ${gpu}; allowed=${STRICT_KV_ALLOWED_GPU_IDS}" >&2
      exit 78
      ;;
  esac
done
echo "CONFIG: ${CONFIG}"
echo "PILOT_OUTPUT_DIR: ${PILOT_OUTPUT_DIR}"
echo "SMOKE_REPORT: ${SMOKE_REPORT}"
echo "DATA_ROOT: ${DATA_ROOT}"
echo "ARRAY_TASK_ID: ${SLURM_ARRAY_TASK_ID}"
echo "ALLOWED_ARRAY_INDICES: ${STRICT_KV_ALLOWED_ARRAY_INDICES}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
echo "WORKERS: 2 independent context workers"
echo "SHARED_PREFILL_MODE: off"

python -m scripts.run_strict_kv_method_specific_pilot_dual_worker \
  --config "${CONFIG}" \
  --stage shard \
  --output-dir "${PILOT_OUTPUT_DIR}" \
  --shard-index "${SLURM_ARRAY_TASK_ID}" \
  --smoke-report "${SMOKE_REPORT}" \
  --workers 2 \
  --resume \
  --heartbeat-seconds 30 \
  --shared-prefill-mode off

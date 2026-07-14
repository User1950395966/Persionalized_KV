#!/bin/bash
#SBATCH --job-name=lamp_kv
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -e
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs outputs
export RUN_ID="${RUN_ID:-$(date +%Y%m%d%H%M)}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Adjust this if your cluster uses a different conda installation.
if [ -f /opt/anaconda3/etc/profile.d/conda.sh ]; then
  source /opt/anaconda3/etc/profile.d/conda.sh
  conda activate "${CONDA_ENV:-lamp}"
fi

echo "Job: ${SLURM_JOB_ID}"
echo "RUN_ID: ${RUN_ID}"
echo "Node: $(hostname)"
echo "Python: $(which python)"
python --version
nvidia-smi || true

srun --exclusive -N1 -n1 python -m scripts.check_run_readiness
bash scripts/run_all_kv_baselines.sh

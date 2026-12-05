#!/bin/bash
#SBATCH --partition=workq
#SBATCH --gpus=0
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --job-name=code2rsi
#SBATCH --output=code2rsi-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the code2rsi/codebase root}"
test -d framework
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
exec "${CODE2RSI_PYTHON:-python3}" -m "$@"

#!/bin/bash
#SBATCH --job-name=ntk_svhn_diagnostic
#SBATCH --chdir=/homes/bcalderara/merge-and-rebase
#SBATCH --output=.log/ntk_residual_analysis/svhn_diagnostic_%j.out
#SBATCH --error=.log/ntk_residual_analysis/svhn_diagnostic_%j.err
#SBATCH --time=00:30:00
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --constraint="gpu_RTX6000_24G|gpu_RTX_A5000_24G|gpu_A40_45G|gpu_L40S_45G"
#SBATCH --account=bcalde_phd
#SBATCH --partition=all_usr_prod
set -euo pipefail
export HF_HOME=/work/horizon_nextarc/bcalderara/hf_cache
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export OUTPUT_ROOT=/work/horizon_nextarc/bcalderara/ntk_residual_analysis_vision8/rerun_20261203
.venv/bin/python scripts/diagnose_svhn_preprocessing.py

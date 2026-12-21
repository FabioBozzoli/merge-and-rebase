#!/bin/bash
#SBATCH --job-name=refract_joint_recovery
#SBATCH --chdir=/homes/bcalderara/merge-and-rebase
#SBATCH --output=/work/intesasanpaolo_phd/merge-and-rebase/results/refract_joint_attention_segments_20261116/recovery_%A_%a.out
#SBATCH --error=/work/intesasanpaolo_phd/merge-and-rebase/results/refract_joint_attention_segments_20261116/recovery_%A_%a.err
#SBATCH --time=04:00:00
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --constraint="gpu_RTX6000_24G|gpu_RTX_A5000_24G|gpu_A40_45G|gpu_L40S_45G|gpu_RTXPro6000B_96G"
#SBATCH --account=bcalde_phd
#SBATCH --partition=all_usr_prod
set -euo pipefail
PROJECT_ROOT=/homes/bcalderara/merge-and-rebase
export PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME=/work/horizon_nextarc/bcalderara/hf_cache
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HF_HUB_DISABLE_PROGRESS_BARS=1
export MR_SERIALIZE_HF_DATASET_PREPARE=1
export OMP_NUM_THREADS=4
"${PYTHON:-${PROJECT_ROOT}/.venv/bin/python}" -m scripts.recover_refract_joint \
    --manifest "${1:?Missing recovery manifest}" --run-index "${SLURM_ARRAY_TASK_ID:?Missing array index}"

#!/bin/bash

#SBATCH --job-name=joint_blocks_vitl14_datacomp
#SBATCH --chdir=/homes/bcalderara/merge-and-rebase
#SBATCH --output=/work/intesasanpaolo_phd/merge-and-rebase/results/refract_joint_block_ridge_20261116/vitl14_datacomp/slurm_backup/job_%A_%a.out
#SBATCH --error=/work/intesasanpaolo_phd/merge-and-rebase/results/refract_joint_block_ridge_20261116/vitl14_datacomp/slurm_backup/job_%A_%a.err
#SBATCH --time=02:00:00
#SBATCH --array=0-119%8
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --constraint="gpu_RTX6000_24G|gpu_RTX_A5000_24G|gpu_A40_45G|gpu_L40S_45G|gpu_RTXPro6000B_96G"
#SBATCH --account=bcalde_phd
#SBATCH --partition=all_usr_prod

set -euo pipefail

PROJECT_ROOT="/homes/bcalderara/merge-and-rebase"
cd "$PROJECT_ROOT"
PYTHON="${PYTHON:-${PROJECT_ROOT}/.venv/bin/python}"
export PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
# Use the environment's Hugging Face cache, like the full-fewshot scripts.
export HF_HUB_DISABLE_PROGRESS_BARS=1
export HF_HOME=/work/horizon_nextarc/bcalderara/hf_cache
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HF_XET_CACHE="${HF_HOME}/xet"
export HF_MODULES_CACHE="${HF_HOME}/modules"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
export MR_SERIALIZE_HF_DATASET_PREPARE=1

TASKS=(Cars DTD EuroSAT GTSRB MNIST RESISC45 SUN397 SVHN)
SHOTS=(1 2 5 10 20)
SEEDS=(33 54 89)
INDEX=${SLURM_ARRAY_TASK_ID:?Submit with sbatch}
N_SHOTS=${#SHOTS[@]}
N_SEEDS=${#SEEDS[@]}
N_RUNS=$(( ${#TASKS[@]} * N_SHOTS * N_SEEDS ))
if (( INDEX < 0 || INDEX >= N_RUNS )); then
    echo "Invalid array index: $INDEX (expected 0..$((N_RUNS - 1)))" >&2
    exit 1
fi
TASK=${TASKS[$((INDEX / (N_SHOTS * N_SEEDS)))]}
K=${SHOTS[$((INDEX / N_SEEDS % N_SHOTS))]}
SEED=${SEEDS[$((INDEX % N_SEEDS))]}

LOG_DIR="/work/intesasanpaolo_phd/merge-and-rebase/results/refract_joint_block_ridge_20261116/vitl14_datacomp/${TASK}/${K}_shots"
mkdir -p "$LOG_DIR"
CUSTOM_LOG="${LOG_DIR}/seed_${SEED}_job_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log"
exec >"$CUSTOM_LOG" 2>&1
CONFIG="${LOG_DIR}/seed_${SEED}_job_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_config.json"

echo "Transfer: vitl14_datacomp; REFRACT joint_block_ridge"
echo "Dataset: ${TASK}; shots: ${K}; seed: ${SEED}"
echo "Node: $(hostname); GPU: ${CUDA_VISIBLE_DEVICES:-unset}"
echo "Log file: ${CUSTOM_LOG}; config: ${CONFIG}"

# The runner materializes the exact task/shot/seed config next to this log,
# then evaluates it; target NLI heads are built before the transfer.
"$PYTHON" scripts/run_refract_joint.py vitl14_datacomp "$INDEX" --strategy joint_block_ridge \
    --config-output "$CONFIG" --output-dir "$LOG_DIR"

#!/bin/bash

#SBATCH --job-name=rn50_linear_probe
#SBATCH --chdir=/homes/bcalderara/merge-and-rebase
#SBATCH --output=.log/rn50_linear_probe/slurm_backup/job_%A_%a.out
#SBATCH --error=.log/rn50_linear_probe/slurm_backup/job_%A_%a.err
#SBATCH --time=3:00:00
#SBATCH --array=0-119
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --constraint="gpu_RTX5000_16G|gpu_RTX6000_24G|gpu_RTX_A5000_24G|gpu_A40_45G|gpu_L40S_45G|gpu_RTXPro6000B_96G"
#SBATCH --account=bcalde_phd
#SBATCH --partition=all_usr_prod

set -euo pipefail

export PYTHONUNBUFFERED=1
export PYTHONPATH=/homes/bcalderara/merge-and-rebase/src
export MR_SVHN_PREPROCESS=1
export MR_SVHN_TARGET_SIZE=96
export MR_SVHN_AUGMENTATION=none

DATASETS=("Cars" "DTD" "EuroSAT" "GTSRB" "MNIST" "RESISC45" "SUN397" "SVHN")
FEW_SHOTS=(1 2 5 10 20)
SEEDS=(33 54 89)

N_SHOTS=${#FEW_SHOTS[@]}
N_SEEDS=${#SEEDS[@]}
SEED_IDX=$((SLURM_ARRAY_TASK_ID % N_SEEDS))
TEMP_IDX=$((SLURM_ARRAY_TASK_ID / N_SEEDS))
SHOT_IDX=$((TEMP_IDX % N_SHOTS))
DATASET_IDX=$((TEMP_IDX / N_SHOTS))

SEED=${SEEDS[$SEED_IDX]}
FEW_SHOT=${FEW_SHOTS[$SHOT_IDX]}
SELECTED_DATASET=${DATASETS[$DATASET_IDX]}

LOG_DIR=".log/rn50_linear_probe/${SELECTED_DATASET}/${FEW_SHOT}_shots"
mkdir -p "$LOG_DIR"
CUSTOM_LOG="${LOG_DIR}/seed_${SEED}_job_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log"
exec >"$CUSTOM_LOG" 2>&1

echo "Model: RN50/openai; backbone frozen; zero-shot head initialization"
echo "Dataset: ${SELECTED_DATASET}; shots: ${FEW_SHOT}; seed: ${SEED}"
echo "SVHN preprocess: ${MR_SVHN_PREPROCESS}; target: ${MR_SVHN_TARGET_SIZE}; augmentation: ${MR_SVHN_AUGMENTATION}"
echo "Node: $(hostname); GPU: ${CUDA_VISIBLE_DEVICES:-unset}"

python -m merge_and_rebase.eval.vision_linear_probe \
  --config configs/vision8_rn50_linear_probe.json \
  --tasks "$SELECTED_DATASET" \
  --seed "$SEED" \
  --linear-probe-shots-per-class "$FEW_SHOT"

#!/bin/bash

#SBATCH --job-name=steer_vitb16_rn50
#SBATCH --chdir=/homes/bcalderara/merge-and-rebase
#SBATCH --output=.log/steer_vitb16_rn50/slurm_backup/job_%A_%a.out
#SBATCH --error=.log/steer_vitb16_rn50/slurm_backup/job_%A_%a.err
#SBATCH --time=8:00:00
#SBATCH --array=0-119
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --constraint="gpu_A40_45G|gpu_L40S_45G|gpu_RTXPro6000B_96G"
#SBATCH --account=bcalde_phd
#SBATCH --partition=boost_usr_prod

set -euo pipefail

export PYTHONUNBUFFERED=1
export PYTHONPATH=/homes/bcalderara/merge-and-rebase/src

mkdir -p .log/steer_vitb16_rn50

DATASETS=("Cars" "DTD" "EuroSAT" "GTSRB" "MNIST" "RESISC45" "SUN397" "SVHN")
FEW_SHOTS=(1 2 5 10 20)
SEEDS=(33 54 89)

N_DATASETS=${#DATASETS[@]}
N_SHOTS=${#FEW_SHOTS[@]}
N_SEEDS=${#SEEDS[@]}

SEED_IDX=$((SLURM_ARRAY_TASK_ID % N_SEEDS))
TEMP_IDX=$((SLURM_ARRAY_TASK_ID / N_SEEDS))
SHOT_IDX=$((TEMP_IDX % N_SHOTS))
DATASET_IDX=$((TEMP_IDX / N_SHOTS))

SEED=${SEEDS[$SEED_IDX]}
FEW_SHOT=${FEW_SHOTS[$SHOT_IDX]}
SELECTED_DATASET=${DATASETS[$DATASET_IDX]}

LOG_DIR=".log/steer_vitb16_rn50/${SELECTED_DATASET}/${FEW_SHOT}_shots"
mkdir -p "$LOG_DIR"
CUSTOM_LOG="${LOG_DIR}/seed_${SEED}_job_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log"
exec >"$CUSTOM_LOG" 2>&1

# Deve coincidere con il preprocessing usato per il checkpoint SVHN.
export MR_SVHN_PREPROCESS=1
export MR_SVHN_TARGET_SIZE=96
export MR_SVHN_AUGMENTATION=none

METHOD_PARAMS=$(cat <<JSON
{"feature_regime":"linear","stage_2_strategy":"block_ridge","block_granularity":"residual",
"block_group_strategy":"concat","block_ridge_mode":"smoothed_residual","rho":0.9,
"stage1_lambda":1.0,"block_ridge_lambda_scaling":"trace","ridge_lambda":0.1,
"few_shot":${FEW_SHOT},"feature_cache_dir":"/work/intesasanpaolo_phd/merge-and-rebase/features/steer_vitb16_rn50",
"force_recompute_features":false,"seed":${SEED}}
JSON
)

echo "Transfer: ViT-B-16/datacomp_xl_s13b_b90k -> RN50/openai"
echo "Array task: ${SLURM_ARRAY_TASK_ID}"
echo "Dataset: ${SELECTED_DATASET}"
echo "Few-shot: ${FEW_SHOT}"
echo "Seed: ${SEED}"
echo "Granularity: residual"
echo "Block ridge: smoothed_residual (rho=0.9)"
echo "Stage 1 lambda: 1.0"
echo "Stage 2 lambda: 0.1 * trace(X^T X) / n"
echo "Alpha: 1.0 (fixed)"
echo "SVHN preprocess: ${MR_SVHN_PREPROCESS} (target=${MR_SVHN_TARGET_SIZE}, augmentation=${MR_SVHN_AUGMENTATION})"
echo "Node: $(hostname)"
echo "Allocated GPU: ${CUDA_VISIBLE_DEVICES:-unset}"
echo "Log file: ${CUSTOM_LOG}"
echo "Method params: ${METHOD_PARAMS}"

python -m merge_and_rebase.eval.vision_rebase \
  --config configs/vision8_steer_vitb16_rn50.json \
  --tasks "$SELECTED_DATASET" \
  --seed "$SEED" \
  --method-params "$METHOD_PARAMS"

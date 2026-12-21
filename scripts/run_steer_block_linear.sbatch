#!/bin/bash

#SBATCH --job-name=steer_linear_blocks
#SBATCH --chdir=/homes/bcalderara/merge-and-rebase
#SBATCH --output=.log/steer_block_linear_smoothed/slurm_backup/_%A_%a.out
#SBATCH --error=.log/steer_block_linear_smoothed/slurm_backup/_%A_%a.err
#SBATCH --time=15:00:00
#SBATCH --array=0-89
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --constraint="gpu_RTX6000_24G|gpu_RTX_A5000_24G|gpu_A40_45G|gpu_L40S_45G"
#SBATCH --account=intesasanpaolo_phd
#SBATCH --partition=all_usr_prod

set -euo pipefail

export PYTHONUNBUFFERED=1
export PYTHONPATH=/homes/bcalderara/merge-and-rebase/src

CONFIGS=(
  "configs/vision8_steer_block_linear.json"
  #"configs/vision8_steer_block_linear_vitb_vitl.json"
)
TRANSFERS=("vitb_vitb") #"vitb_vitl")
DATASETS=("EuroSAT" "Cars" "RESISC45" "GTSRB" "SUN397" "DTD")
FEW_SHOTS=(1 2 5 10 20)
SEEDS=(33 54 89)

N_DATASETS=${#DATASETS[@]}
N_SHOTS=${#FEW_SHOTS[@]}
N_SEEDS=${#SEEDS[@]}
RUNS_PER_TRANSFER=$((N_DATASETS * N_SHOTS * N_SEEDS))

TRANSFER_IDX=$((SLURM_ARRAY_TASK_ID / RUNS_PER_TRANSFER))
LOCAL_ID=$((SLURM_ARRAY_TASK_ID % RUNS_PER_TRANSFER))
SEED_IDX=$((LOCAL_ID % N_SEEDS))
TEMP_IDX=$((LOCAL_ID / N_SEEDS))
SHOT_IDX=$((TEMP_IDX % N_SHOTS))
DATASET_IDX=$((TEMP_IDX / N_SHOTS))

CONFIG_PATH=${CONFIGS[$TRANSFER_IDX]}
TRANSFER=${TRANSFERS[$TRANSFER_IDX]}
SELECTED_DATASET=${DATASETS[$DATASET_IDX]}
FEW_SHOT=${FEW_SHOTS[$SHOT_IDX]}
SEED=${SEEDS[$SEED_IDX]}

LOG_DIR=".log/steer_block_linear_independent/${TRANSFER}/${SELECTED_DATASET}/${FEW_SHOT}_shots"
mkdir -p "$LOG_DIR"
CUSTOM_LOG="${LOG_DIR}/seed_${SEED}_job_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log"
exec > "$CUSTOM_LOG" 2>&1

echo "Granularity: linear"
echo "Block ridge mode: smoothed_residual"
echo "Rho: 0.9"
echo "Block group strategy: concat"
echo "Stage 2 lambda scaling: trace"
echo "Stage 2 regularization: 0.1"
echo "Transfer: ${TRANSFER}"
echo "Dataset: ${SELECTED_DATASET}"
echo "Few-shot: ${FEW_SHOT}"
echo "Seed: ${SEED}"
echo "Config: ${CONFIG_PATH}"
echo "Node: $(hostname)"
echo "Allocated GPU: ${CUDA_VISIBLE_DEVICES:-unset}"
echo "Log file: ${CUSTOM_LOG}"

METHOD_PARAMS=$(cat <<JSON
{"feature_regime":"linear","stage_2_strategy":"block_ridge","block_granularity":"linear","rho":0.9,
"block_group_strategy":"concat","block_ridge_mode":"smoothed_residual","stage1_lambda":1.0,
"block_ridge_lambda_scaling":"trace","ridge_lambda":0.1,
"few_shot":${FEW_SHOT},"feature_cache_dir":"/work/intesasanpaolo_phd/merge-and-rebase/features/steer_block_linear_independent/${TRANSFER}",
"force_recompute_features":false,"seed":${SEED}}
JSON
)

python -m merge_and_rebase.eval.vision_rebase \
  --config "$CONFIG_PATH" \
  --tasks "$SELECTED_DATASET" \
  --method-params "$METHOD_PARAMS"

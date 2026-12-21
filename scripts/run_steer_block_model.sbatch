#!/bin/bash

#SBATCH --job-name=steer_model_block
#SBATCH --chdir=/homes/bcalderara/merge-and-rebase
#SBATCH --output=.log/steer_model_block_%A_%a.out
#SBATCH --error=.log/steer_model_block_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --array=0-1
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --constraint="gpu_A40_45G|gpu_L40S_45G"
#SBATCH --account=intesasanpaolo_phd
#SBATCH --partition=boost_usr_prod

set -euo pipefail

export PYTHONUNBUFFERED=1
export PYTHONPATH=/homes/bcalderara/merge-and-rebase/src

CONFIGS=(
  "configs/vision8_steer_block_model.json"
  "configs/vision8_steer_block_model_vitb_vitl.json"
)

python -m merge_and_rebase.eval.vision_rebase \
  --config "${CONFIGS[$SLURM_ARRAY_TASK_ID]}"

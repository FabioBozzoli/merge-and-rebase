#!/bin/bash
#SBATCH --job-name=vitl14_datacomp_ntk_retry
#SBATCH --chdir=/homes/bcalderara/merge-and-rebase
#SBATCH --output=.log/vitl14_datacomp_ntk_vision8/retry_20261130/job_%A_%a.out
#SBATCH --error=.log/vitl14_datacomp_ntk_vision8/retry_20261130/job_%A_%a.err
#SBATCH --array=0,7
#SBATCH --time=24:00:00
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --constraint="gpu_RTXPro6000B_96G"
#SBATCH --account=bcalde_phd
#SBATCH --partition=boost_usr_prod

set -euo pipefail
PROJECT_ROOT=/homes/bcalderara/merge-and-rebase
cd "$PROJECT_ROOT"
PYTHON="${PYTHON:-${PROJECT_ROOT}/.venv/bin/python}"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME=/work/horizon_nextarc/bcalderara/hf_cache
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS=8
export MR_SERIALIZE_HF_DATASET_PREPARE=1
# Use standard dataset preprocessing, including for SVHN.
export MR_SVHN_PREPROCESS=0

TASKS=(Cars EuroSAT DTD MNIST RESISC45 GTSRB SUN397 SVHN)
INDEX=${SLURM_ARRAY_TASK_ID:?Submit as a Slurm array}
if (( INDEX < 0 || INDEX >= ${#TASKS[@]} )); then
    echo "Invalid array index: $INDEX" >&2
    exit 1
fi
TASK=${TASKS[$INDEX]}
CONFIG=src/merge_and_rebase/finetune/configs/vision-ntk-vitl14-datacomp-vision8-retry.yaml
RUN_CONFIG=".log/vitl14_datacomp_ntk_vision8/retry_20261130/config_${SLURM_ARRAY_JOB_ID}_${INDEX}.yaml"
cp "$CONFIG" "$RUN_CONFIG"
echo "Task: $TASK; ViT-L-14/datacomp_xl_s13b_b90k; linearized NTK; seed 42"
echo "Config: $RUN_CONFIG; node: $(hostname)"
"$PYTHON" -m merge_and_rebase.finetune.train_vision \
    --vision-config "$RUN_CONFIG" --datasets "$TASK" --device cuda

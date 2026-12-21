#!/bin/bash

# Full over/underfitting analysis for Steer global_mlp on nonlinear caches.
# The output directory is stable across submissions so a timed-out or
# interrupted job can be submitted again and resume completed trajectories.

#SBATCH --job-name=steer_mlp_overfit
#SBATCH --chdir=/homes/bcalderara/merge-and-rebase
#SBATCH --output=.log/steer_mlp_overfit_%j.out
#SBATCH --error=.log/steer_mlp_overfit_%j.err
#SBATCH --time=24:00:00
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --constraint="gpu_RTX6000_24G|gpu_RTX_A5000_24G|gpu_A40_45G|gpu_L40S_45G"
#SBATCH --account=intesasanpaolo_phd
#SBATCH --partition=all_usr_prod

set -euo pipefail

PROJECT_ROOT="/homes/bcalderara/merge-and-rebase"
WORK_ROOT="/work/intesasanpaolo_phd/merge-and-rebase"
PYTHON="${PROJECT_ROOT}/.venv/bin/python"

CONFIG_SAME="${CONFIG_SAME:-${PROJECT_ROOT}/configs/vision8_steer_nonlinear.json}"
CONFIG_CROSS="${CONFIG_CROSS:-${PROJECT_ROOT}/configs/vision8_steer_vitb_vitl_nonlinear.json}"
OUTPUT_DIR="${OUTPUT_DIR:-${WORK_ROOT}/results/steer_global_mlp_overfitting}"

SEEDS="${SEEDS:-33,54,89}"
SHOTS="${SHOTS:-1,2,5,10,20}"
HIDDEN_DIMS="${HIDDEN_DIMS:-128,512,1024,2048}"
CAPACITY_SWEEP_SHOT="${CAPACITY_SWEEP_SHOT:-2}"
MAX_EPOCHS="${MAX_EPOCHS:-300}"
CHECKPOINT_EPOCHS="${CHECKPOINT_EPOCHS:-0,1,2,5,10,20,50,100,150,200,250,300}"
METRIC_BATCH_SIZE="${METRIC_BATCH_SIZE:-4096}"
TASKS="${TASKS:-}"

if [[ ! -x "${PYTHON}" ]]; then
    echo "Python environment not found or not executable: ${PYTHON}" >&2
    exit 1
fi
for config_path in "${CONFIG_SAME}" "${CONFIG_CROSS}"; do
    if [[ ! -f "${config_path}" ]]; then
        echo "Config not found: ${config_path}" >&2
        exit 1
    fi
done

mkdir -p "${PROJECT_ROOT}/.log" "${OUTPUT_DIR}" "${WORK_ROOT}/.cache/matplotlib" "${WORK_ROOT}/.cache/fontconfig"
cd "${PROJECT_ROOT}"

export PYTHONUNBUFFERED=1
export PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}"
export MPLCONFIGDIR="${WORK_ROOT}/.cache/matplotlib"
export XDG_CACHE_HOME="${WORK_ROOT}/.cache"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "GPU: ${CUDA_VISIBLE_DEVICES:-unset}"
echo "Same-architecture config: ${CONFIG_SAME}"
echo "Cross-architecture config: ${CONFIG_CROSS}"
echo "Tasks: ${TASKS:-all Vision8 tasks}"
echo "Seeds: ${SEEDS}"
echo "Shots: ${SHOTS}"
echo "Hidden dimensions: ${HIDDEN_DIMS}"
echo "Maximum epochs: ${MAX_EPOCHS}"
echo "Output/resume directory: ${OUTPUT_DIR}"

args=(
    "${PROJECT_ROOT}/scripts/analyze_steer_global_mlp_overfitting.py"
    --configs "${CONFIG_SAME}" "${CONFIG_CROSS}"
    --seeds "${SEEDS}"
    --shots "${SHOTS}"
    --hidden-dims "${HIDDEN_DIMS}"
    --capacity-sweep-shot "${CAPACITY_SWEEP_SHOT}"
    --max-epochs "${MAX_EPOCHS}"
    --checkpoint-epochs "${CHECKPOINT_EPOCHS}"
    --metric-batch-size "${METRIC_BATCH_SIZE}"
    --device cuda
    --output-dir "${OUTPUT_DIR}"
    --resume
)

if [[ -n "${TASKS}" ]]; then
    args+=(--tasks "${TASKS}")
fi

"${PYTHON}" "${args[@]}"

echo "Completed. Main reports:"
echo "  ${OUTPUT_DIR}/report.md"
echo "  ${OUTPUT_DIR}/report.pdf"

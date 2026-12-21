#!/bin/bash

# Evaluate both converted T5 checkpoint groups on their corresponding NLI tasks.

#SBATCH --job-name=eval_t5_ckpts
#SBATCH --chdir=/homes/bcalderara/merge-and-rebase
#SBATCH --output=.log/eval_t5_ckpts_%j.out
#SBATCH --error=.log/eval_t5_ckpts_%j.err
#SBATCH --time=04:00:00
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --constraint="gpu_RTX6000_24G|gpu_RTX_A5000_24G|gpu_A40_45G|gpu_L40S_45G"
#SBATCH --account=intesasanpaolo_phd
#SBATCH --partition=all_usr_prod

set -euo pipefail

PROJECT_ROOT="/homes/bcalderara/merge-and-rebase"
WORK_ROOT="/work/intesasanpaolo_phd/merge-and-rebase"
PYTHON="${PROJECT_ROOT}/.venv/bin/python"
NTK_DIR="${WORK_ROOT}/checkpoints_t5_converted/t5base_6text_noreg_ntk"
NONLINEAR_DIR="${WORK_ROOT}/checkpoints_t5_converted/t5base_6text_noreg_nonlinear_v2"
OUTPUT_DIR="${OUTPUT_DIR:-${WORK_ROOT}/eval_t5_checkpoints/${SLURM_JOB_ID}}"

TASKS="${TASKS:-snli,mnli,sick,qnli,rte,scitail}"
SPLIT="${SPLIT:-test}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-4}"
MAX_LENGTH="${MAX_LENGTH:-256}"
MAX_SAMPLES="${MAX_SAMPLES:-}"

mkdir -p "${PROJECT_ROOT}/.log" "${OUTPUT_DIR}"
cd "${PROJECT_ROOT}"

export PYTHONUNBUFFERED=1
export PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}"
export HF_HOME="${WORK_ROOT}/hf_cache"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false

for checkpoint_dir in "${NTK_DIR}" "${NONLINEAR_DIR}"; do
    if [[ ! -d "${checkpoint_dir}" ]]; then
        echo "Checkpoint directory not found: ${checkpoint_dir}" >&2
        exit 1
    fi
done
if [[ ! -x "${PYTHON}" ]]; then
    echo "Python environment not found: ${PYTHON}" >&2
    exit 1
fi

echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "GPU: ${CUDA_VISIBLE_DEVICES:-unset}"
echo "Tasks: ${TASKS}"
echo "Split: ${SPLIT}"
echo "Output: ${OUTPUT_DIR}"

args=(
    "${NTK_DIR}"
    "${NONLINEAR_DIR}"
    --tasks "${TASKS}"
    --split "${SPLIT}"
    --batch-size "${BATCH_SIZE}"
    --num-workers "${NUM_WORKERS}"
    --max-length "${MAX_LENGTH}"
    --device cuda
    --output-dir "${OUTPUT_DIR}"
)

if [[ -n "${MAX_SAMPLES}" ]]; then
    args+=(--max-samples "${MAX_SAMPLES}")
fi

"${PYTHON}" -m scripts.eval_t5_encoder_checkpoints "${args[@]}"

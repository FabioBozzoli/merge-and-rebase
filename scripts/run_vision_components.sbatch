#!/bin/bash
#SBATCH --job-name=vision_components_b16_l14
#SBATCH --chdir=/homes/bcalderara/merge-and-rebase
#SBATCH --output=.log/vision_costs/components_%A_%a.out
#SBATCH --error=.log/vision_costs/components_%A_%a.err
#SBATCH --array=0-1%2
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_usr_prod
#SBATCH --account=bcalde_phd
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --constraint="gpu_L40S_45G"
set -euo pipefail
cd /homes/bcalderara/merge-and-rebase
export PYTHONPATH="${PWD}/src:${PWD}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export HF_HOME=/homes/bcalderara/.cache/huggingface
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HF_HUB_CACHE="${HF_HOME}/hub"
export HUGGINGFACE_HUB_CACHE="${HF_HUB_CACHE}"
export HF_HUB_DISABLE_PROGRESS_BARS=1
export HF_HUB_OFFLINE=0
export HF_DATASETS_OFFLINE=0
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export MR_SVHN_PREPROCESS=1
export MR_SVHN_TARGET_SIZE=96
export MR_SVHN_AUGMENTATION=none
TASKS=(DTD SVHN)
TASK="${TASKS[${SLURM_ARRAY_TASK_ID}]}"
RUN_ROOT="/work/tesi_bcalderara/merge-and-rebase/benchmarks/vision_components/job_${SLURM_ARRAY_JOB_ID}"
mkdir -p "${RUN_ROOT}/protocol"
cp scripts/run_vision_components.sbatch "${RUN_ROOT}/protocol/task_${SLURM_ARRAY_TASK_ID}.sbatch"
cp scripts/benchmark_vision_components.py "${RUN_ROOT}/protocol/components_${SLURM_ARRAY_TASK_ID}.py"
cp scripts/benchmark_costs.py "${RUN_ROOT}/protocol/training_${SLURM_ARRAY_TASK_ID}.py"
cp configs/benchmark_vision_vitb16_vitl14_datacomp.json "${RUN_ROOT}/protocol/config_${SLURM_ARRAY_TASK_ID}.json"
echo "Dataset ${TASK}; source ViT-B16 DataComp; target ViT-L14 DataComp; node ${SLURMD_NODENAME}"
echo "Result directory: ${RUN_ROOT}/${TASK}"
.venv/bin/python scripts/benchmark_vision_components.py \
 --config "${RUN_ROOT}/protocol/config_${SLURM_ARRAY_TASK_ID}.json" \
 --task "${TASK}" --seeds 33,42,54 --shots 10 \
 --candidates 32,64,128,256 --warmup 5 --repeats 10 \
 --output "${RUN_ROOT}/${TASK}"

#!/bin/bash
#SBATCH --job-name=text_costs
#SBATCH --chdir=/homes/bcalderara/merge-and-rebase
#SBATCH --output=.log/text_costs_%j.out
#SBATCH --error=.log/text_costs_%j.err
#SBATCH --time=12:00:00
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --constraint="gpu_RTX6000_24G|gpu_RTX_A5000_24G|gpu_A40_45G|gpu_L40S_45G|gpu_RTXPro6000B_96G"
#SBATCH --account=bcalde_phd
#SBATCH --partition=all_usr_prod

set -euo pipefail
cd /homes/bcalderara/merge-and-rebase
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/src:$PWD"
export HF_HOME=/work/intesasanpaolo_phd/merge-and-rebase/hf_cache
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
OUTPUT="${OUTPUT:-$PWD/results/text_costs/job_${SLURM_JOB_ID}}"
echo "Job $SLURM_JOB_ID on $(hostname); output=$OUTPUT"
.venv/bin/python -m scripts.benchmark_text_costs \
    --config configs/benchmark_text_costs.json --output "$OUTPUT"

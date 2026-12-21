#!/bin/bash
#SBATCH --job-name=vision_costs_b16_l14
#SBATCH --chdir=/homes/bcalderara/merge-and-rebase
#SBATCH --output=.log/vision_costs/job_%A_%a.out
#SBATCH --error=.log/vision_costs/job_%A_%a.err
#SBATCH --array=0-7%2
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_usr_prod
#SBATCH --account=bcalde_phd
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --constraint="gpu_A40_45G|gpu_L40S_45G|gpu_RTXPro6000B_96G"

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
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MR_SVHN_PREPROCESS=1
export MR_SVHN_TARGET_SIZE=96
export MR_SVHN_AUGMENTATION=none

TASKS=(Cars DTD EuroSAT GTSRB MNIST RESISC45 SUN397 SVHN)
TASK="${TASKS[${SLURM_ARRAY_TASK_ID:?Submit as an array}]}"
RUN_ROOT="/work/tesi_bcalderara/merge-and-rebase/benchmarks/vision_costs/job_${SLURM_ARRAY_JOB_ID}"
mkdir -p "${RUN_ROOT}/protocol"
cp scripts/run_vision_costs_vitb16_vitl14.sbatch "${RUN_ROOT}/protocol/task_${SLURM_ARRAY_TASK_ID}.sbatch"
cp scripts/benchmark_costs.py "${RUN_ROOT}/protocol/benchmark_costs_${SLURM_ARRAY_TASK_ID}.py"
cp configs/benchmark_vision_vitb16_vitl14_datacomp.json "${RUN_ROOT}/protocol/config_${SLURM_ARRAY_TASK_ID}.json"
echo "Vision costs ViT-B16 DataComp -> ViT-L14 DataComp: task=${TASK}; array=${SLURM_ARRAY_JOB_ID}; node=${SLURMD_NODENAME}"
echo "Output: ${RUN_ROOT}/${TASK}"
.venv/bin/python - <<'PY'
import torch
from pathlib import Path
import tempfile
root = Path('/work/tesi_bcalderara/merge-and-rebase/benchmarks/vision_costs')
with tempfile.TemporaryFile(dir=root) as f:
    f.write(b'benchmark storage probe\n')
    f.flush()
if not torch.cuda.is_available():
    raise RuntimeError('CUDA unavailable in the allocated GPU job')
print('GPU:', torch.cuda.get_device_name(0), flush=True)
print('VRAM bytes:', torch.cuda.get_device_properties(0).total_memory, flush=True)
PY

.venv/bin/python scripts/benchmark_costs.py \
  --config "${RUN_ROOT}/protocol/config_${SLURM_ARRAY_TASK_ID}.json" \
  --tasks "${TASK}" --shots 10 --seeds 33,42,54 --repeats 1 \
  --epochs 50 --batch-size 16 --num-workers 4 --device cuda:0 --dtype fp32 \
  --warmup 5 --forward-batches 30 \
  --methods source_forward,linear_probe,kd,refract_cold,refract_warm \
  --output "${RUN_ROOT}/${TASK}"

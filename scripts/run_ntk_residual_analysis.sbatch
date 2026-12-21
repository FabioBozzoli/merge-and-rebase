#!/bin/bash
#SBATCH --job-name=ntk_residuals
#SBATCH --chdir=/homes/bcalderara/merge-and-rebase
#SBATCH --output=.log/ntk_residual_analysis/job_%A_%a.out
#SBATCH --error=.log/ntk_residual_analysis/job_%A_%a.err
#SBATCH --time=01:00:00
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --constraint="gpu_RTX6000_24G|gpu_RTX_A5000_24G|gpu_A40_45G|gpu_L40S_45G"
#SBATCH --account=bcalde_phd
#SBATCH --partition=all_usr_prod
set -euo pipefail
PROJECT_ROOT=/homes/bcalderara/merge-and-rebase
export PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME=/work/horizon_nextarc/bcalderara/hf_cache
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export MR_SERIALIZE_HF_DATASET_PREPARE=1
export MR_SVHN_PREPROCESS=0
# Diagnose GPU visibility before loading models or datasets. CUDA failures on a
# node are infrastructure failures; the supervisor will exclude that node.
"${PROJECT_ROOT}/.venv/bin/python" - <<'GPU_CHECK'
import json
import os
import socket
import torch
print('GPU_PREFLIGHT', json.dumps(dict(node=socket.gethostname(),
    visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
    requested_cpus=os.environ.get('SLURM_CPUS_PER_TASK'))), flush=True)
if not torch.cuda.is_available():
    raise RuntimeError('GPU_PREFLIGHT_FAILED: No CUDA GPUs are available')
x = torch.ones((16, 16), device='cuda')
_ = x @ x
torch.cuda.synchronize()
print('GPU_PREFLIGHT_OK', torch.cuda.get_device_name(0), flush=True)
GPU_CHECK
SHARDS=32
INDEX=${SLURM_ARRAY_TASK_ID:?Submit with --array}
PAIR=$(( INDEX / SHARDS ))
SHARD=$(( INDEX % SHARDS ))
TASKS=(Cars EuroSAT DTD MNIST RESISC45 GTSRB SUN397 SVHN)
if (( PAIR < 0 || PAIR > 15 )); then exit 1; fi
ARCH=vitb16
if (( PAIR >= 8 )); then ARCH=vitl14; fi
EXTRA=(--output "${OUTPUT_ROOT:-/work/horizon_nextarc/bcalderara/ntk_residual_analysis_vision8}")
if [[ ${PILOT:-0} == 1 ]]; then EXTRA+=(--pilot); fi
"${PROJECT_ROOT}/.venv/bin/python" scripts/analyze_ntk_residuals.py \
    --arch "$ARCH" --task "${TASKS[$((PAIR % 8))]}" \
    --shards "$SHARDS" --shard "$SHARD" "${EXTRA[@]}"

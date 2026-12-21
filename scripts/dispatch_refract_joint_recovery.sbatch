#!/bin/bash
#SBATCH --job-name=refract_recovery_dispatch
#SBATCH --chdir=/homes/bcalderara/merge-and-rebase
#SBATCH --output=/work/intesasanpaolo_phd/merge-and-rebase/results/refract_joint_attention_segments_20261116/recovery_dispatch_%j.out
#SBATCH --error=/work/intesasanpaolo_phd/merge-and-rebase/results/refract_joint_attention_segments_20261116/recovery_dispatch_%j.err
#SBATCH --time=00:15:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --account=bcalde_phd
#SBATCH --partition=all_usr_prod
set -euo pipefail
PROJECT_ROOT=/homes/bcalderara/merge-and-rebase
export PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
"${PYTHON:-${PROJECT_ROOT}/.venv/bin/python}" -m scripts.recover_refract_joint

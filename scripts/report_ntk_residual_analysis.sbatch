#!/bin/bash
#SBATCH --job-name=report_ntk_residuals
#SBATCH --chdir=/homes/bcalderara/merge-and-rebase
#SBATCH --output=.log/ntk_residual_analysis/report_%j.out
#SBATCH --error=.log/ntk_residual_analysis/report_%j.err
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --account=bcalde_phd
#SBATCH --partition=all_usr_prod
set -euo pipefail
export PYTHONPATH=/homes/bcalderara/merge-and-rebase/src
export MPLCONFIGDIR="${TMPDIR:-/tmp}/ntk_residual_mpl_${SLURM_JOB_ID}"
export OMP_NUM_THREADS=4
.venv/bin/python scripts/report_ntk_residuals.py \
    --output "${OUTPUT_ROOT:-/work/horizon_nextarc/bcalderara/ntk_residual_analysis_vision8}"

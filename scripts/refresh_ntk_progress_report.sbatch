#!/bin/bash
#SBATCH --job-name=ntk_progress_html
#SBATCH --chdir=/homes/bcalderara/merge-and-rebase
#SBATCH --output=.log/ntk_residual_analysis/progress_%j.out
#SBATCH --error=.log/ntk_residual_analysis/progress_%j.err
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --account=bcalde_phd
#SBATCH --partition=all_usr_prod
set -euo pipefail
export PYTHONPATH=/homes/bcalderara/merge-and-rebase/src
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/ntk_progress_mpl_${SLURM_JOB_ID}"
export OMP_NUM_THREADS=4
.venv/bin/python scripts/update_ntk_progress_report.py \
    --output "${OUTPUT_ROOT:?Set OUTPUT_ROOT}" \
    --analysis-job "${ANALYSIS_JOB:?Set ANALYSIS_JOB}" \
    --interval-minutes "${INTERVAL_MINUTES:-10}" --reschedule

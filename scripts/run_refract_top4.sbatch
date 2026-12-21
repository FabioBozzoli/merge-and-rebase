#!/bin/bash
#SBATCH --job-name=refract_top4
#SBATCH --chdir=/homes/bcalderara/merge-and-rebase-top4
#SBATCH --partition=all_usr_prod
#SBATCH --account=bcalde_phd
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-15%4

set -euo pipefail
PROJECT_ROOT=/homes/bcalderara/merge-and-rebase-top4
PYTHON=/homes/bcalderara/merge-and-rebase/.venv/bin/python
OUTPUT_ROOT=${1:?Pass experiment output directory}
INDEX=${SLURM_ARRAY_TASK_ID:?Slurm array index required}
export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
cd "$PROJECT_ROOT"
echo "Index=$INDEX node=$(hostname) source=origin/steer-unified"
trap '"$PYTHON" scripts/report_refract_top4.py --output "$OUTPUT_ROOT"' EXIT
"$PYTHON" scripts/run_refract_top4.py --index "$INDEX" --output "$OUTPUT_ROOT"

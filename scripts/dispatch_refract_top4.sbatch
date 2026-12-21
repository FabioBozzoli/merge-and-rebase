#!/bin/bash
#SBATCH --job-name=refract_top4_dispatch
#SBATCH --chdir=/homes/bcalderara/merge-and-rebase-top4
#SBATCH --partition=all_usr_prod
#SBATCH --account=bcalde_phd
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
set -euo pipefail
OUTPUT_ROOT=${1:?Pass experiment output directory}
PYTHON=/homes/bcalderara/merge-and-rebase/.venv/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=/homes/bcalderara/merge-and-rebase-top4/src
cd /homes/bcalderara/merge-and-rebase-top4
"$PYTHON" scripts/dispatch_refract_top4.py --output "$OUTPUT_ROOT"

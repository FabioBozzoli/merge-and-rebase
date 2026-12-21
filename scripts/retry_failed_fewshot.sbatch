#!/bin/bash
#SBATCH --job-name=fewshot_retry_audit
#SBATCH --chdir=/homes/bcalderara/merge-and-rebase
#SBATCH --output=.log/fewshot_retry/slurm_backup/job_%j.out
#SBATCH --error=.log/fewshot_retry/slurm_backup/job_%j.err
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --account=bcalde_phd
#SBATCH --partition=all_usr_prod
set -euo pipefail
cd /homes/bcalderara/merge-and-rebase
.venv/bin/python scripts/retry_failed_fewshot.py --submit

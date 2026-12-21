#!/bin/bash
#SBATCH --job-name=migrate_fewshot_checkpoints
#SBATCH --chdir=/homes/bcalderara/merge-and-rebase
#SBATCH --output=.log/fewshot_retry/slurm_backup/migrate_%j.out
#SBATCH --error=.log/fewshot_retry/slurm_backup/migrate_%j.err
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --account=bcalde_phd
#SBATCH --partition=all_usr_prod
set -euo pipefail
.venv/bin/python scripts/migrate_fewshot_checkpoints.py

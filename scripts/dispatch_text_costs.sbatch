#!/bin/bash
#SBATCH --job-name=text_costs_dispatch
#SBATCH --chdir=/homes/bcalderara/merge-and-rebase
#SBATCH --output=.log/text_costs_dispatch_%j.out
#SBATCH --error=.log/text_costs_dispatch_%j.err
#SBATCH --time=00:10:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --account=bcalde_phd
#SBATCH --partition=all_usr_prod

set -euo pipefail
cd /homes/bcalderara/merge-and-rebase
.venv/bin/python scripts/dispatch_text_costs.py

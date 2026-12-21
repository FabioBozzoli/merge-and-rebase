#!/bin/bash
#SBATCH --job-name=vision_report_update
#SBATCH --chdir=/homes/bcalderara/merge-and-rebase
#SBATCH --output=.log/vision_costs/report_update_%j.out
#SBATCH --error=.log/vision_costs/report_update_%j.err
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_usr_prod
#SBATCH --account=bcalde_phd
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
set -euo pipefail
cd /homes/bcalderara/merge-and-rebase
.venv/bin/python scripts/build_vision_comparison_report.py --supplement "${1:?Pass output root}" --output results/confronto_completo_vision.md --require-complete

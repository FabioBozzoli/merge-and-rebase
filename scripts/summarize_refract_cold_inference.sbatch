#!/bin/bash
#SBATCH --job-name=refract_cold_summary
#SBATCH --chdir=/homes/bcalderara/merge-and-rebase
#SBATCH --output=.log/vision_costs/cold_inference_summary_%j.out
#SBATCH --error=.log/vision_costs/cold_inference_summary_%j.err
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_usr_prod
#SBATCH --account=bcalde_phd
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
set -euo pipefail
cd /homes/bcalderara/merge-and-rebase
.venv/bin/python scripts/summarize_refract_cold_inference.py "${1:?Pass output root}"

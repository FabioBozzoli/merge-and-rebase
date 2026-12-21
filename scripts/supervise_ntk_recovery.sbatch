#!/bin/bash
#SBATCH --job-name=ntk_supervisor
#SBATCH --chdir=/homes/bcalderara/merge-and-rebase
#SBATCH --output=.log/ntk_residual_analysis/supervision_cluster.log
#SBATCH --error=.log/ntk_residual_analysis/supervision_cluster.log
#SBATCH --open-mode=append
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --account=bcalde_phd
#SBATCH --partition=all_usr_prod
set -uo pipefail
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export OUTPUT_ROOT="${OUTPUT_ROOT:-/work/horizon_nextarc/bcalderara/ntk_residual_analysis_vision8/rerun_20261203}"
.venv/bin/python -u scripts/supervise_ntk_recovery.py --output "$OUTPUT_ROOT" \
    --max-active 8 --poll-seconds 60 --run-for-seconds 36000
CONTROLLER_EXIT=$?
# Another controller owns the lock: do not create a duplicate chain.
if [[ "$CONTROLLER_EXIT" == 75 ]]; then exit 0; fi
.venv/bin/python - <<'HANDOFF'
import json, os, subprocess
from pathlib import Path
root=Path(os.environ['OUTPUT_ROOT'])
state=json.loads((root/'supervision/state.json').read_text())
if not state.get('finished') and not state.get('paused_reason') and not (root/'supervision/STOP').exists():
    job=subprocess.check_output(['sbatch','--parsable','--dependency=afterany:'+os.environ['SLURM_JOB_ID'],
        '--export=ALL','scripts/supervise_ntk_recovery.sbatch'],text=True).strip().split(';')[0]
    path=root/'supervision/cluster_handoff.json'
    path.write_text(json.dumps(dict(previous_job=os.environ['SLURM_JOB_ID'],next_job=job),indent=2))
    print('CONTROLLER_HANDOFF',job,flush=True)
HANDOFF

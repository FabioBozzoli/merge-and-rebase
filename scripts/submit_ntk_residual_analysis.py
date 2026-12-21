"""Validate checkpoint readiness and schedule sharded analysis after a successful pilot.

Dry run by default. Rerun after Cars/SVHN training completes to add missing pairs.
Existing chunk files are validated and skipped by the worker.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from analyze_ntk_residuals import TASKS, DEFAULT_OUTPUT, checkpoint_for

ROOT = Path(__file__).resolve().parents[1]


def readiness(arch, task):
    p = checkpoint_for(arch, task)
    summary = p.parent / 'full__linearized_ntk.json'
    if not p.is_file() or not summary.is_file():
        return False
    data = json.loads(summary.read_text())
    return data.get('last_epoch') == data.get('hparams', {}).get('epochs')


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--output', default=DEFAULT_OUTPUT)
    p.add_argument('--submit', action='store_true')
    p.add_argument('--pilot-job', help='Existing successful/pending pilot array to use as afterok dependency')
    p.add_argument('--concurrency', type=int, default=8)
    args = p.parse_args()
    ready, missing, indices = [], [], []
    for pair in range(16):
        arch, task = ('vitb16' if pair < 8 else 'vitl14'), TASKS[pair % 8]
        if readiness(arch, task):
            ready.append(f'{arch}/{task}')
            indices.extend(range(pair*32, (pair+1)*32))
        else:
            missing.append(f'{arch}/{task}')
    plan = dict(ready=ready, blocked=missing, output=args.output, shards_per_pair=32)
    print(json.dumps(plan, indent=2), flush=True)
    if not args.submit:
        return
    if not indices:
        raise RuntimeError('No completed checkpoints')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    # Fail before submitting hundreds of jobs when the output quota is exhausted.
    probe = out / f'.write_probe_{os.getpid()}'
    probe.write_bytes(b'quota check\n')
    probe.unlink()
    (ROOT / '.log/ntk_residual_analysis').mkdir(parents=True, exist_ok=True)
    def submit(*options):
        command = ['sbatch', '--parsable', *options]
        response = subprocess.check_output(command, cwd=ROOT, text=True).strip()
        job = response.split(';')[0]
        if not job.isdigit():
            raise RuntimeError(f'Unexpected sbatch output: {response}')
        return job
    pilot = args.pilot_job or submit('--array=0,288%2', f'--export=ALL,PILOT=1,OUTPUT_ROOT={out}',
                                     'scripts/run_ntk_residual_analysis.sbatch')
    array = ','.join(map(str, indices)) + f'%{args.concurrency}'
    job = submit(f'--dependency=afterok:{pilot}', f'--array={array}',
                 f'--export=ALL,PILOT=0,OUTPUT_ROOT={out}', 'scripts/run_ntk_residual_analysis.sbatch')
    report = submit(f'--dependency=afterany:{job}', f'--export=ALL,OUTPUT_ROOT={out}',
                    'scripts/report_ntk_residual_analysis.sbatch')
    progress = submit(f'--export=ALL,OUTPUT_ROOT={out},ANALYSIS_JOB={job}',
                      'scripts/refresh_ntk_progress_report.sbatch')
    resource_receipt = out / f'resource_update_{job}.json'
    subprocess.check_call([sys.executable, 'scripts/resize_ntk_analysis_resources.py',
                           '--job', job, '--apply', '--receipt', str(resource_receipt)], cwd=ROOT)
    plan.update(pilot_job=pilot, analysis_job=job, report_job=report, progress_job=progress,
                resource_receipt=str(resource_receipt))
    target = out / f'submission_{job}.json'
    target.write_text(json.dumps(plan, indent=2))
    print(json.dumps(plan, indent=2))

if __name__ == '__main__':
    main()

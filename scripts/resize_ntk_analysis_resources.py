"""Resize only pending NTK array tasks in place; keep outputs and dependencies."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

SMALL = ['gpu_RTX6000_24G', 'gpu_RTX_A5000_24G']
# The cluster's job-submit policy explicitly recommends allowing these as fallbacks.
FALLBACK = ['gpu_A40_45G', 'gpu_L40S_45G']


def profile(index):
    is_base = index < 256
    features = (['gpu_2080_11G', 'gpu_2080Ti_11G'] if is_base else []) + SMALL + FALLBACK
    return dict(model='vitb16' if is_base else 'vitl14', cpus=4,
                ram_mb=8192 if is_base else 16384, features='|'.join(features),
                partition='all_usr_prod', qos='all_usr_prod', walltime='01:00:00')


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--job', type=int, required=True)
    p.add_argument('--apply', action='store_true')
    p.add_argument('--receipt', type=Path)
    args = p.parse_args()
    listing = subprocess.check_output(['squeue', '-h', '-r', '-j', str(args.job), '-t', 'PENDING', '-o', '%i'], text=True)
    indices = []
    for value in listing.split():
        parent, index = value.split('_')
        if int(parent) != args.job or not 0 <= int(index) < 512:
            raise ValueError(f'Unexpected array task {value}')
        indices.append(int(index))
    plan = dict(job=args.job, updated=datetime.now(timezone.utc).isoformat(), profiles=[])
    for is_base in (True, False):
        selected = sorted(i for i in indices if (i < 256) == is_base)
        if not selected:
            continue
        spec = profile(selected[0])
        command = ['scontrol', 'update', 'JobId='+','.join(f'{args.job}_{i}' for i in selected),
                   f'Partition={spec["partition"]}', f'QOS={spec["qos"]}',
                   f'Features={spec["features"]}', f'MinMemoryNode={spec["ram_mb"]}',
                   f'CPUsPerTask={spec["cpus"]}', f'NumCPUs={spec["cpus"]}',
                   f'MinCPUsNode={spec["cpus"]}', f'TresPerTask=cpu={spec["cpus"]}',
                   f'TimeLimit={spec["walltime"]}']
        entry = dict(**spec, n_pending=len(selected), indices=selected, applied=False)
        plan['profiles'].append(entry)
        print(json.dumps({k:v for k,v in entry.items() if k != 'indices'}), flush=True)
        if args.apply:
            result = subprocess.run(command, capture_output=True, text=True)
            entry.update(applied=result.returncode == 0, returncode=result.returncode,
                         stdout=result.stdout, stderr=result.stderr)
            if args.receipt:
                args.receipt.write_text(json.dumps(plan, indent=2))
            if result.returncode:
                raise RuntimeError(f'Partial resource update; inspect receipt: {result.stderr[:2000]} {result.stdout[:2000]}')
    if args.receipt and args.apply:
        args.receipt.write_text(json.dumps(plan, indent=2))
    print('Applied' if args.apply else 'Dry run', sum(x['n_pending'] for x in plan['profiles']), 'pending tasks', flush=True)

if __name__ == '__main__':
    main()

"""After the original arrays finish, submit one array for missing/failed results."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from scripts.run_refract_joint import VISION_TASKS, TEXT_TASKS, ROOT

RESULTS = Path('/work/intesasanpaolo_phd/merge-and-rebase/results/refract_joint_attention_segments_20261116')
PAIRS = ['vitb16_laion2b', 'vitl14_datacomp', 't5_large', 'roberta_base']


def configurations():
    for pair in PAIRS:
        vision = pair.startswith('vit')
        tasks = VISION_TASKS if vision else TEXT_TASKS
        shots = [1, 2, 5, 10, 20] if vision else [200, 300, 500]
        index = 0
        for task in tasks:
            for k in shots:
                for seed in [33, 54, 89]:
                    output = RESULTS / pair / task / f'{k}_shots'
                    name = f'{pair}_{task}_K{k}_seed{seed}'
                    yield dict(pair=pair, index=index, task=task, shots=k, seed=seed,
                               output=str(output), summary=str(output / f'{name}.json'))
                    index += 1


def succeeded(item):
    try:
        data = json.loads(Path(item['summary']).read_text())
        return data['run_logging']['status'] == 'success' and bool(data['test_results'])
    except (OSError, ValueError, KeyError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--run-index', type=int)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.run_index is not None:
        if args.manifest is None:
            parser.error('--manifest is required')
        item = json.loads(args.manifest.read_text())[args.run_index]
        if succeeded(item):
            print(f"Already successful; skipping {item}", flush=True)
            return
        output = Path(item['output'])
        output.mkdir(parents=True, exist_ok=True)
        job = os.environ.get('SLURM_ARRAY_JOB_ID', 'local')
        idx = os.environ.get('SLURM_ARRAY_TASK_ID', str(args.run_index))
        log = output / f"seed_{item['seed']}_recovery_{job}_{idx}.log"
        config = output / f"seed_{item['seed']}_recovery_{job}_{idx}_config.json"
        command = [sys.executable, str(ROOT / 'scripts/run_refract_joint.py'), item['pair'], str(item['index']),
                   '--config-output', str(config), '--output-dir', str(output)]
        print(f"Recovering {item['pair']} {item['task']} K={item['shots']} seed={item['seed']}; log={log}", flush=True)
        with log.open('w') as stream:
            subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
        return
    pending = [item for item in configurations() if not succeeded(item)]
    print(f'{348 - len(pending)} successful configurations; {len(pending)} to recover.', flush=True)
    if args.dry_run:
        from collections import Counter
        print(json.dumps(dict(Counter(item['pair'] for item in pending)), indent=2))
        return
    manifest = RESULTS / f"recovery_manifest_{os.environ.get('SLURM_JOB_ID', 'local')}.json"
    manifest.write_text(json.dumps(pending, indent=2) + '\n')
    if not pending:
        print('Nothing to recover.', flush=True)
        return
    command = ['sbatch', '--parsable', f'--array=0-{len(pending)-1}%4',
               str(ROOT / 'scripts/run_refract_joint_recovery.sbatch'), str(manifest)]
    job = subprocess.check_output(command, text=True).strip()
    (RESULTS / f'recovery_submission_{os.environ.get("SLURM_JOB_ID", "local")}.json').write_text(
        json.dumps(dict(job_id=job, manifest=str(manifest), configurations=len(pending)), indent=2) + '\n')
    print(f'Submitted recovery array {job} for {len(pending)} configurations; manifest={manifest}', flush=True)


if __name__ == '__main__':
    main()

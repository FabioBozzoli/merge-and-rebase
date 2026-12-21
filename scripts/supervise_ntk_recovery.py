"""Bounded Slurm recovery controller for the existing NTK measurement shards.

Runs in tmux. Only failed/missing shards are submitted. New resource profiles
must pass a one-task canary before further tasks use that profile. No scientific
analysis code or checkpoint is modified by this controller.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
TASKS = ['Cars','EuroSAT','DTD','MNIST','RESISC45','GTSRB','SUN397','SVHN']
TERMINAL = {'COMPLETED','FAILED','TIMEOUT','OUT_OF_MEMORY','CANCELLED','NODE_FAIL','PREEMPTED','BOOT_FAIL','DEADLINE'}
SMALL = ['gpu_RTX5000_16G','gpu_RTX6000_24G','gpu_RTX_A5000_24G','gpu_A40_45G','gpu_L40S_45G']


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic(path, value):
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def completed(root, index):
    arch = 'vitb16' if index < 256 else 'vitl14'
    pair = index // 32 % 8
    directory = root / 'measurements' / arch / TASKS[pair]
    path = directory / f'shard_{index % 32:02d}' / 'complete.json'
    manifest_path = directory / 'manifest.json'
    if not path.exists() or not manifest_path.exists():
        return False
    marker = json.loads(path.read_text())
    manifest = json.loads(manifest_path.read_text())
    import hashlib
    identity = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    expected = len(range(index % 32, manifest['test_size'], 32))
    return marker['identity'] == identity and marker['n_examples'] == expected


def classify(text, state):
    if 'Disk quota exceeded' in text or 'No space left on device' in text:
        return 'storage'
    if 'No CUDA GPUs are available' in text or 'GPU_PREFLIGHT_FAILED' in text or 'CUDA driver' in text:
        return 'cuda_node'
    if 'CUDA out of memory' in text or 'torch.OutOfMemoryError' in text or 'torch.cuda.OutOfMemoryError' in text:
        return 'gpu_memory'
    if state == 'OUT_OF_MEMORY' or 'oom_kill' in text or 'oom-kill' in text:
        return 'host_memory'
    if state == 'TIMEOUT' or 'DUE TO TIME LIMIT' in text:
        return 'timeout'
    if state in {'NODE_FAIL','BOOT_FAIL','PREEMPTED'}:
        return 'node_failure'
    return 'unknown'


def command(args, **kwargs):
    return subprocess.check_output(args, cwd=ROOT, text=True, timeout=60, **kwargs).strip()


def accounting(jobs):
    if not jobs:
        return {}
    result = {}
    text = command(['sacct','-n','-X','-j',','.join(jobs),'-o','JobID%40,State%30,NodeList%120','-P'])
    for line in text.splitlines():
        fields = line.strip().split('|')
        if len(fields) >= 3 and '_' in fields[0]:
            job, index = fields[0].rsplit('_',1)
            if index.isdigit() and job in jobs:
                result[(job,int(index))] = (fields[1].split()[0].rstrip('+'),fields[2])
    return result


def family(index):
    return 'vitb16' if index < 256 else 'vitl14_svhn' if index >= 480 else 'vitl14'


def resource_spec(index, override, disabled=()):
    base = index < 256
    minimum = override.get('gpu_min', 11 if base else 16)
    features = (['gpu_2080_11G','gpu_2080Ti_11G'] if minimum <= 11 else [])
    features += (['gpu_RTX5000_16G'] if minimum <= 16 else [])
    features += (['gpu_RTX6000_24G','gpu_RTX_A5000_24G'] if minimum <= 24 else [])
    features += ['gpu_A40_45G','gpu_L40S_45G']
    features = [f for f in features if f not in disabled]
    if not features:
        raise RuntimeError('No validated GPU feature remains available')
    return dict(features='|'.join(features), cpus=4,
                ram_gb=override.get('ram_gb',8 if base else 16),
                hours=override.get('hours',2 if index >= 480 else 1))


def submit(indices, spec, state, root, canary):
    export = f'ALL,OUTPUT_ROOT={root},PILOT=0'
    response = command(['sbatch','--parsable',f'--array={",".join(map(str,indices))}%{min(8,len(indices))}',
        '--partition=all_usr_prod','--qos=all_usr_prod',f'--constraint={spec["features"]}',
        f'--mem={spec["ram_gb"]}G',
        '--cpus-per-task=4',f'--time={spec["hours"]}:00:00',f'--export={export}',
        'scripts/run_ntk_residual_analysis.sbatch'])
    job = response.split(';')[0]
    if not job.isdigit():
        raise RuntimeError(f'Unexpected sbatch response: {response}')
    record = dict(job=job,indices=indices,handled=[],submitted=now(),canary=canary,spec=spec,
                  family=family(indices[0]),verified=False)
    state['batches'].append(record)
    for index in indices:
        key=str(index)
        state['attempts'][key]=state['attempts'].get(key,0)+1
    state['events'].append(dict(at=now(),event='submitted',**record))
    print(now(),'SUBMITTED',job,indices,'canary',canary,spec,flush=True)
    return record


def recover_failure(index, batch, status, node, text, state):
    category = classify(text,status)
    event = dict(at=now(),event='failed',job=batch['job'],index=index,state=status,node=node,
                 category=category,log=f'.log/ntk_residual_analysis/job_{batch["job"]}_{index}.err')
    state['events'].append(event)
    print(now(),'FAILURE',event,flush=True)
    key=str(index)
    override=state['overrides'].setdefault(key,{})
    if category in {'cuda_node','node_failure'}:
        if not node or node in {'None assigned','(null)','Unknown'} or ',' in node or '[' in node:
            state['blocked'][key]='Cannot identify a single failed GPU node'
        else:
            state['excluded_nodes']=sorted(set(state['excluded_nodes'])|{node})
            # This cluster forbids --exclude. Avoid the failing GPU family using
            # the documented constraint mechanism instead of bypassing policy.
            features=command(['sinfo','-h','-N','-n',node,'-o','%f'])
            gpu_features={f for line in features.splitlines() for f in line.split(',') if f.startswith('gpu_')}
            if not gpu_features:
                state['paused_reason']=f'Cannot safely avoid failed node {node} using its GPU features'
            state['disabled_gpu_features']=sorted(set(state.get('disabled_gpu_features',[]))|gpu_features)
    elif category=='timeout':
        override['hours']=min(4,batch['spec']['hours']*2)
        if batch['spec']['hours']>=4:
            state['blocked'][key]='Timeout even with four-hour limit'
    elif category=='gpu_memory':
        minimum=override.get('gpu_min',11 if index<256 else 16)
        override['gpu_min']=16 if minimum<16 else 24 if minimum<24 else 45
        if minimum>=45:
            state['blocked'][key]='GPU memory failure even on 45 GB profile'
    elif category=='host_memory':
        override['ram_gb']=min(32,batch['spec']['ram_gb']*2)
        if batch['spec']['ram_gb']>=32:
            state['blocked'][key]='Host memory failure even with 32 GB RAM'
    elif category=='storage':
        state['paused_reason']='Storage quota/full disk: automatic submissions stopped'
    else:
        state['blocked'][key]='Unclassified error: inspection required; no blind retry'
    if state['attempts'].get(key,0)>=3:
        state['blocked'][key]='Three recovery attempts reached; inspection required'
    # Any newly adjusted profile must pass another isolated canary.
    state['gates'].pop(batch['family'],None)


def tick(state, root, max_active):
    complete={i for i in range(512) if completed(root,i)}
    remaining_batches=[b for b in state['batches'] if len(b['handled'])<len(b['indices'])]
    records=accounting(sorted({b['job'] for b in remaining_batches}))
    active=set()
    for batch in remaining_batches:
        for index in batch['indices']:
            if index in batch['handled']:
                continue
            status,node=records.get((batch['job'],index),('UNKNOWN','Unknown'))
            if index in complete:
                batch['handled'].append(index)
                state['gates'][batch['family']]=True
                state['events'].append(dict(at=now(),event='completed',job=batch['job'],index=index))
            elif status in TERMINAL:
                path=ROOT/f'.log/ntk_residual_analysis/job_{batch["job"]}_{index}.err'
                text=path.read_text(errors='replace')[-16000:] if path.exists() else ''
                recover_failure(index,batch,status,node,text,state)
                batch['handled'].append(index)
            else:
                active.add(index)
    state.update(updated=now(),complete_shards=len(complete),active_indices=sorted(active))
    state['missing_indices']=sorted(set(range(512))-complete)
    if state.get('paused_reason') or (root/'supervision/STOP').exists():
        return
    capacity=max(0,max_active-len(active))
    candidates=[i for i in state['missing_indices'] if i not in active and str(i) not in state['blocked']]
    # Isolated canary for each architecture/time profile before parallel submissions.
    for group in ('vitb16','vitl14','vitl14_svhn'):
        members=[i for i in candidates if family(i)==group]
        if not capacity or not members:
            continue
        if not state['gates'].get(group):
            if any(family(i)==group for i in active):
                continue
            members=members[:1]
            canary=True
        else:
            first_spec=resource_spec(members[0],state['overrides'].get(str(members[0]),{}),state.get('disabled_gpu_features',[]))
            members=[i for i in members if resource_spec(i,state['overrides'].get(str(i),{}),state.get('disabled_gpu_features',[]))==first_spec][:capacity]
            canary=False
        spec=resource_spec(members[0],state['overrides'].get(str(members[0]),{}),state.get('disabled_gpu_features',[]))
        batch=submit(members,spec,state,root,canary)
        active.update(members)
        capacity-=len(members)
        state['active_indices']=sorted(active)
        atomic(root/'supervision/state.json',state)
    # Report updates follow each live recovery batch, independently of the laptop.
    live=[b['job'] for b in state['batches'] if any(i in active for i in b['indices'] if i not in b['handled'])]
    signature=','.join(sorted(set(live)))
    if signature and signature!=state.get('report_signature'):
        report_env=dict(os.environ, OUTPUT_ROOT=str(root), ANALYSIS_JOB=signature, INTERVAL_MINUTES='10')
        report_job=command(['sbatch','--parsable','--export=ALL',
            'scripts/refresh_ntk_progress_report.sbatch'], env=report_env).split(';')[0]
        state.update(report_signature=signature,report_job=report_job)
    if not active and not candidates:
        state['finished']=True
        state['finished_at']=now()
        state['outcome']='complete' if len(complete)==512 else 'needs_attention'
        report_job=command(['sbatch','--parsable',f'--export=ALL,OUTPUT_ROOT={root}',
                            'scripts/report_ntk_residual_analysis.sbatch']).split(';')[0]
        state['final_report_job']=report_job


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-active',type=int,default=8)
    p.add_argument('--poll-seconds',type=int,default=60)
    p.add_argument('--once',action='store_true')
    p.add_argument('--run-for-seconds',type=int,default=0)
    args=p.parse_args()
    directory=args.output/'supervision';directory.mkdir(parents=True,exist_ok=True)
    with (directory/'controller.lock').open('w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print('A recovery controller is already active',flush=True)
            raise SystemExit(75)
        path=directory/'state.json'
        state=json.loads(path.read_text()) if path.exists() else dict(started=now(),excluded_nodes=['rezzonico'],
            attempts={},overrides={},blocked={},gates={},batches=[],events=[],finished=False)
        state.setdefault('disabled_gpu_features',['gpu_RTX5000_16G'])
        started=time.monotonic()
        while not state.get('finished'):
            try:
                tick(state,args.output,args.max_active)
                state.pop('controller_error',None)
            except Exception as exc:
                state['controller_error']=f'{type(exc).__name__}: {exc}'
                print(now(),state['controller_error'],flush=True)
            atomic(path,state)
            print(now(),'STATUS',state.get('complete_shards'),'complete;',len(state.get('active_indices',[])),
                  'active;',len(state['blocked']),'blocked',flush=True)
            if args.once or state.get('paused_reason') or (directory/'STOP').exists() or (args.run_for_seconds and time.monotonic()-started>=args.run_for_seconds):
                break
            if not state.get('finished'):
                time.sleep(args.poll_seconds)

if __name__=='__main__':
    main()

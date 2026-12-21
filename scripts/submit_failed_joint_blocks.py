"""Submit only failed/missing joint_block_ridge configurations after cache validation."""
import argparse
import json
from pathlib import Path
import subprocess

from scripts.recover_refract_joint import configurations,succeeded
from scripts.run_refract_joint import ROOT

RESULTS=Path('/work/intesasanpaolo_phd/merge-and-rebase/results/refract_joint_block_ridge_20261116')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    groups={pair:[] for pair in ('t5_large','roberta_base','vitb16_laion2b','vitl14_datacomp')}
    rows=[]
    for row in configurations():
        row=dict(row)
        old=Path(row['output'])
        output=RESULTS/old.relative_to(old.parents[2])
        row['output']=str(output)
        row['summary']=str(output/Path(row['summary']).name)
        if not succeeded(row):groups[row['pair']].append(row['index']);rows.append(row)
    print(json.dumps({k:len(v) for k,v in groups.items()},indent=2),flush=True)
    if args.dry_run:return
    preparation=subprocess.check_output(['sbatch','--parsable',str(ROOT/'scripts/prepare_joint_block_dataset_cache.sbatch')],text=True).strip()
    jobs={}
    for pair,indices in groups.items():
        if not indices:continue
        array=','.join(map(str,indices))+('%3' if not pair.startswith('vit') else '%8')
        job=subprocess.check_output(['sbatch','--parsable',f'--dependency=afterok:{preparation}',
                                     '--kill-on-invalid-dep=yes',f'--array={array}',
                                     str(ROOT/f'scripts/run_joint_block_ridge_{pair}.sbatch')],text=True).strip()
        jobs[pair]=job;print(pair,job,len(indices),'runs',flush=True)
    record={'prepare_job':preparation,'jobs':jobs,'configurations':rows,
            'hf_cache':'/work/horizon_nextarc/bcalderara/hf_cache'}
    path=RESULTS/f'horizon_recovery_{preparation}.json'
    path.write_text(json.dumps(record,indent=2)+'\n')
    print('Manifest:',path,flush=True)


if __name__=='__main__':main()

"""Submit remaining tasks only after both full pilot tasks pass resource/result checks."""
import argparse
import json
from pathlib import Path
import subprocess
from run_refract_top4 import SHOTS, SEEDS, MODES, atomic_json


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();root=args.output
    for pair,task in [('vitb16_laion2b','DTD'),('vitl14_datacomp','SUN397')]:
        base=root/pair/task
        status=json.loads((base/'job_status.json').read_text())
        if status['failed'] or status['seconds'] > 7200 or status['max_rss_kb'] > 24*1024**2:
            raise RuntimeError(f'Pilot requires investigation/resource adjustment: {status}')
        for k in SHOTS:
            for seed in SEEDS:
                selections=[]
                for mode in MODES:
                    dest=base/f'K{k}_seed{seed}'/mode
                    r=json.loads((dest/'result.json').read_text())
                    if r['status'] != 'success' or not (dest/'coefficients.pt').is_file():
                        raise RuntimeError(f'Incomplete pilot {dest}')
                    ids=r['selection']['selected_source_ids'];norms=r['selection']['norms']
                    expected=sorted(sorted(range(13), key=lambda b:(-norms[b],b))[:4])
                    if ids != expected:
                        raise RuntimeError(f'Wrong top-four selection {dest}')
                    selections.append(r['selection'])
                if selections[0] != selections[1]:
                    raise RuntimeError('Smoothing modes used different selections/support')
        print('PILOT VERIFIED',pair,task,status,flush=True)
    record=root/'remaining_submission.json'
    if record.is_file():
        print('Already submitted',record.read_text(),flush=True);return
    cmd=['sbatch','--parsable','--array=0,2-13,15%4',
        f'--output={root}/slurm/%A_%a.out',f'--error={root}/slurm/%A_%a.err',
        'scripts/run_refract_top4.sbatch',str(root)]
    job=subprocess.check_output(cmd,text=True).strip()
    atomic_json(record,dict(job_id=job,command=cmd))
    print('SUBMITTED',job,flush=True)


if __name__=='__main__':main()

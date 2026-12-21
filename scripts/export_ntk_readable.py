"""Export a standalone HTML with literal tables and embedded full-test figures."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from analyze_ntk_residuals import TASKS
from update_ntk_progress_report import collect_pair, make_charts, atomic_text, training_results
from render_ntk_static import standalone
from ntk_profile_similarity import make_comparisons


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--destination',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(4)
    data=dict(updated=datetime.now(timezone.utc).isoformat(),pairs={},training=training_results())
    for arch in ['vitb16','vitl14']:
        for task in TASKS:
            key=arch+'/'+task
            try:
                pair=collect_pair(args.output/'measurements'/arch/task,args.output/'progress_cache')
                if 'full' in pair.get('views',{}):
                    # Only embed one scientific figure per pair. All K-per-class
                    # tables are literal HTML, avoiding repeated large images.
                    chart_pair=dict(pair,views={'full':pair['views']['full']})
                    make_charts(chart_pair,args.output,key)
                data['pairs'][key]=pair
                print(key,pair['state'],pair['n'],pair['expected'],flush=True)
            except Exception as exc:
                data['pairs'][key]=dict(state='validation_failed',n=0,expected=None,views={},error=str(exc))
                print(key,'ERROR',str(exc),flush=True)
    diagnostic=args.output/'supervision/svhn_preprocessing_diagnostic.json'
    if diagnostic.exists():
        checked=json.loads(diagnostic.read_text())
        expected=checked.get('expected',{}).get('test_top1')
        custom=checked.get('candidates',{}).get('custom_96',{}).get('test',{}).get('accuracy')
        if expected is not None and custom is not None and abs(expected-custom)<1e-12:
            pair=data['pairs'].get('vitb16/SVHN',{})
            if pair.get('state')=='validation_failed':
                pair['error']=pair.get('error','')+' Diagnostica: il checkpoint usa preprocessing SVHN personalizzato (resize 96 + padding), che riproduce esattamente il riferimento. Le norme qui disponibili usano il preprocessing standard e devono essere ricalcolate.'
    data['profile_comparison']=make_comparisons(data['pairs'],args.output)
    page=standalone(data)
    assert '<script' not in page.lower()
    assert page.count('<td>')>100
    atomic_text(args.destination,page)
    atomic_text(args.output/'results_readable.html',page)
    # Fix the previously supplied local file as well.
    atomic_text(ROOT/'results/analisi_residui_NTK_risultati_disponibili.html',page)
    info={k:dict(state=v['state'],n=v['n'],expected=v['expected'],error=v.get('error')) for k,v in data['pairs'].items()}
    atomic_text(args.output/'readable_status.json',json.dumps(dict(updated=data['updated'],pairs=info),indent=2))
    print('EXPORTED',args.destination,args.destination.stat().st_size,'bytes',flush=True)

if __name__=='__main__':main()

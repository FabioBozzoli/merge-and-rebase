"""Aggregate completed top-4 runs and update literal HTML tables."""
import argparse
import csv
import fcntl
from html import escape
import io
import json
from pathlib import Path
import re
import statistics
from run_refract_top4 import TASKS, PAIRS, SHOTS, SEEDS, MODES, atomic_json

DELIVERY = Path('/homes/bcalderara/merge-and-rebase/results')


def insert_section(page, section):
    page = re.sub(r'<section id="refract-top4".*?</section>', '', page, flags=re.S)
    if '<section id="metric-guide"' in page:
        return page.replace('<section id="metric-guide"', section + '<section id="metric-guide"', 1)
    return page.replace('</main>', section + '</main>', 1)


def report(root, publish=True):
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.report.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        results, details, aggregate = [], [], []
        for pair in PAIRS:
            for task in TASKS:
                for k in SHOTS:
                    for seed in SEEDS:
                        for mode in MODES:
                            path = root / pair / task / f'K{k}_seed{seed}' / mode / 'result.json'
                            if not path.is_file():
                                continue
                            r = json.loads(path.read_text())
                            if r.get('status') != 'success':
                                continue
                            results.append(r)
                            norm = r['selection']['norms']; ids = r['selection']['selected_source_ids']
                            groups = r['selection']['target_site_groups']
                            details.append(dict(pair=pair, task=task, shots=k, seed=seed, mode=mode,
                                accuracy=r['refract']['accuracy'], baseline=r['baseline']['accuracy'],
                                delta_accuracy_pp=r['delta_accuracy_pp'], selected_source_ids=json.dumps(ids),
                                target_groups=json.dumps([groups[s] for s in ids]), norms=json.dumps(norm)))
        rows = []
        for pair in PAIRS:
            for task in TASKS:
                for k in SHOTS:
                    cells = [escape(pair), task, str(k)]
                    for mode in MODES:
                        subset = [r for r in results if (r['pair'],r['task'],r['shots'],r['mode']) == (pair,task,k,mode)]
                        if not subset:
                            cells.append('In attesa (0/3)'); continue
                        values = [100*r['refract']['accuracy'] for r in subset]
                        mean = statistics.mean(values)
                        std = statistics.stdev(values) if len(values)>1 else None
                        delta = statistics.mean(r['delta_accuracy_pp'] for r in subset)
                        cells.append(f'{mean:.2f} ± {std:.2f}% · Δ {delta:+.2f} pp ({len(subset)}/3)' if std is not None
                                     else f'{mean:.2f}% · Δ {delta:+.2f} pp (1/3; SD non disponibile)')
                        aggregate.append(dict(pair=pair,task=task,shots=k,mode=mode,n=len(subset),accuracy_pct_mean=mean,
                                              accuracy_pct_std=std,delta_accuracy_pp_mean=delta))
                    rows.append('<tr>'+''.join('<td>'+c+'</td>' for c in cells)+'</tr>')
        def table(headers, rows):
            return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+escape(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>'
        section = '<section id="refract-top4" class="card"><h2>ReFract lineare · quattro maggiori residui source</h2>'
        section += f'<p>Valutazioni completate: <strong>{len(results)}/480</strong>. K indica esempi per classe; seed 33, 54, 89. Media ± deviazione standard campionaria sui seed disponibili; Δ rispetto al target pretrainato.</p>'
        section += '<p>Selezione dei quattro massimi tra tutti i 13 gruppi tramite media sul support di ||J_b f⁰ Δθ_b||₂: cambiamento delle feature finali dovuto al finetuning, prima del trasporto. Output incluso nella graduatoria; stem nel gruppo 0. α=1; smoothing ρ=0,9 sui soli gruppi mantenuti in ordine di profondità. Valutazione nelle feature e con le head cachate.</p>'
        section += table(['Trasferimento','Dataset','K','Senza smoothing','Con smoothing'],rows)
        section += '<details><summary>Norme source e blocchi selezionati per run</summary>'
        drows=[]
        for r in results:
            if r['mode'] != 'independent': continue
            sel=r['selection']; ids=sel['selected_source_ids']
            values=[r['pair'],r['task'],str(r['shots']),str(r['seed']),str(ids),
                    str([sel['target_site_groups'][s] for s in ids]),
                    '; '.join(f'{b}: {v:.6f}' for b,v in enumerate(sel['norms']))]
            drows.append('<tr>'+''.join('<td>'+escape(v)+'</td>' for v in values)+'</tr>')
        section += table(['Trasferimento','Dataset','K','Seed','Source mantenuti','Target corrispondenti','Norme dei 13 residui'],drows)+'</details></section>'
        atomic_json(root/'summary.json',dict(completed=len(results),expected=480,aggregate=aggregate,runs=details))
        for name, records in [('runs.csv', details), ('aggregate.csv', aggregate)]:
            buf=io.StringIO()
            if records:
                writer=csv.DictWriter(buf,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
            tmp=root/f'.{name}.tmp';tmp.write_text(buf.getvalue());tmp.replace(root/name)
        tmp=root/'.index.tmp';tmp.write_text('<!doctype html><html lang="it"><meta charset="utf-8"><title>ReFract top-4</title><style>body{font:14px system-ui;margin:30px}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:8px}.scroll{overflow:auto}td{white-space:nowrap}</style><main>'+section+'</main></html>');tmp.replace(root/'index.html')
        if publish:
            tmp=DELIVERY/'.refract_top4_section.tmp';tmp.write_text(section);tmp.replace(DELIVERY/'refract_top4_section.html')
            for name in ['analisi_NTK_con_tabelle_e_risultati.html','analisi_residui_NTK_risultati_disponibili.html']:
                path=DELIVERY/name
                if path.is_file():
                    tmp=path.with_suffix('.top4.tmp');tmp.write_text(insert_section(path.read_text(),section));tmp.replace(path)
        print(f'REPORT {len(results)}/480 {root / "index.html"}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--no-publish',action='store_true');args=p.parse_args()
    report(args.output,not args.no_publish)

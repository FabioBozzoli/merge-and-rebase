"""Similarity of relative STEER norm-mass profiles, not of semantic knowledge."""
from __future__ import annotations
import base64
import csv
import hashlib
from html import escape
import io
import json
import math
from pathlib import Path
import re

TASKS=['Cars','EuroSAT','DTD','MNIST','RESISC45','GTSRB','SUN397','SVHN']
METRICS={'feature':'contribution.feature.l2','logits':'contribution.logits.l2'}


def normalized_depth_mass(values,bins=12):
    """Mass-preserving rebinning of transformer groups; output is a separate bin.

    Input values are E_x ||d_g(x)||, not squared norms or an energy attribution.
    The first group includes stem, exactly as in the repository partition.
    """
    if len(values)<2 or bins<1 or any(not math.isfinite(x) or x<0 for x in values):
        raise ValueError('Expected finite nonnegative block norms and a separate output group')
    total=sum(values)
    if total==0:
        return None
    n=len(values)-1
    mass=[0.]*bins
    for i,value in enumerate(values[:-1]):
        left,right=i/n,(i+1)/n
        for j in range(bins):
            overlap=max(0.,min(right,(j+1)/bins)-max(left,j/bins))
            mass[j]+=value/total*overlap*n
    return mass+[values[-1]/total]


def distribution_similarity(p,q):
    """S=1-sqrt(JS divergence in base 2); 1 identical, 0 disjoint."""
    if len(p)!=len(q) or not p or abs(sum(p)-1)>1e-8 or abs(sum(q)-1)>1e-8:
        raise ValueError('Expected normalized distributions on the same support')
    if any(x<0 or not math.isfinite(x) for x in [*p,*q]):
        raise ValueError('Invalid mass')
    middle=[(a+b)/2 for a,b in zip(p,q)]
    kl=lambda a:sum(x*math.log2(x/m) for x,m in zip(a,middle) if x>0)
    divergence=max(0.,min(1.,.5*(kl(p)+kl(q))))
    return 1-math.sqrt(divergence)


def compare(pairs,task,subset,exclude_svhn=False):
    result=dict(task=task,subset=subset,status='unavailable',reason='',n=None,metrics={})
    a,b=[pairs.get(f'{arch}/{task}',{}) for arch in ['vitb16','vitl14']]
    if task=='SVHN' and exclude_svhn:
        result['reason']='SVHN ViT-B richiede il preprocessing personalizzato: le misure standard devono essere ricalcolate.'
        return result
    va,vb=a.get('views',{}).get(subset),b.get('views',{}).get(subset)
    if not va or not vb:
        result['reason']='Misure mancanti per uno dei due modelli.'
        return result
    if not a.get('test_fingerprint') or a['test_fingerprint']!=b.get('test_fingerprint'):
        result['reason']='Identità del test diversa tra modelli.'
        return result
    if va.get('test_indices')!=vb.get('test_indices') or va.get('n')!=vb.get('n'):
        result['reason']='Campioni disponibili diversi: confronto non calcolato.'
        return result
    result['n']=va['n']
    result['status']='validated' if a['state']==b['state']=='complete' and va['complete'] and vb['complete'] else 'provisional'
    if result['status']=='provisional':
        result['reason']='Confronto descrittivo: copertura o verifiche di accuracy ancora aperte.'
    for space,key in METRICS.items():
        x,y=va['metrics'].get(key,{}).get('mean'),vb['metrics'].get(key,{}).get('mean')
        if not isinstance(x,list) or not isinstance(y,list) or len(x)!=13 or len(y)!=25:
            result.update(status='unavailable',reason='Partizione STEER attesa: 13 gruppi A e 25 gruppi B.',metrics={})
            return result
        pa,pb=normalized_depth_mass(x),normalized_depth_mass(y)
        if pa is None or pb is None:
            result.update(status='unavailable',reason='Profilo nullo: distribuzione non definita.',metrics={})
            return result
        result['metrics'][space]=dict(similarity=distribution_similarity(pa,pb),a=pa,b=pb)
    return result


def svhn_requires_recalculation(root):
    p=root/'supervision/svhn_preprocessing_diagnostic.json'
    if not p.exists():return False
    diagnostic=json.loads(p.read_text())
    expected=diagnostic.get('expected',{}).get('test_top1')
    custom=diagnostic.get('candidates',{}).get('custom_96',{}).get('test',{}).get('accuracy')
    manifest=root/'measurements/vitb16/SVHN/manifest.json'
    uses_custom=json.loads(manifest.read_text()).get('svhn_custom_preprocess',False) if manifest.exists() else False
    return not uses_custom and expected is not None and custom is not None and abs(expected-custom)<1e-12


def atomic_text(path,text):
    import os
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(f'.{os.getpid()}.tmp');tmp.write_text(text);tmp.replace(path)


def plot_overview(rows,path):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(11,6))
    colors={'feature':'#245c71','logits':'#9a6549'}
    seen=set()
    for i,row in enumerate(rows):
        for j,space in enumerate(['feature','logits']):
            metric=row['metrics'].get(space)
            if not metric:continue
            score=metric['similarity'];provisional=row['status']!='validated'
            ax.barh(i+(j-.5)*.28,score,height=.25,color=colors[space],
                    alpha=.55 if provisional else 1.,hatch='///' if provisional else None,
                    label=('Feature STEER' if space=='feature' else 'Logits STEER') if space not in seen else None)
            seen.add(space)
            ax.text(max(.02,score-.015),i+(j-.5)*.28,f'{score:.3f}',va='center',ha='right',color='white',fontsize=9)
        if not row['metrics']:
            ax.text(.02,i,'Non confrontabile: vedi nota',va='center',color='#6b7280',fontsize=9)
    ax.set_yticks(range(len(rows)),[r['task']+(' †' if r['status']=='provisional' else '') for r in rows])
    ax.set_ylim(len(rows)-.4,-.6);ax.set_xlim(0,1);ax.set_xlabel('Somiglianza S = 1 − distanza Jensen–Shannon (base 2)')
    ax.set_title('A: ViT-B/16 vs B: ViT-L/14 · profili relativi dei cambiamenti NTK\nTest completo; † tratteggio = confronto provvisorio',fontsize=12)
    ax.grid(axis='x',alpha=.15)
    if seen:
        from matplotlib.patches import Patch
        handles=[Patch(facecolor=colors['feature'],label='Feature STEER'),
                 Patch(facecolor=colors['logits'],label='Logits STEER'),
                 Patch(facecolor='white',edgecolor='#687580',hatch='///',label='Verifiche aperte')]
        ax.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,-.16),ncol=3,frameon=False)
    fig.tight_layout();fig.savefig(path,dpi=150);fig.savefig(path.with_suffix('.pdf'));plt.close(fig)


def plot_profiles(row,path):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(12,7))
    for ax,space in zip(axes,['feature','logits']):
        metric=row['metrics'][space]
        x=list(range(13))
        ax.bar([i-.2 for i in x],[100*v for v in metric['a']],width=.38,color='#245c71',label='A · ViT-B/16')
        ax.bar([i+.2 for i in x],[100*v for v in metric['b']],width=.38,color='#c98638',label='B · ViT-L/14')
        ax.set_xticks(x,[f'{i+1}/12' for i in range(12)]+['output'])
        ax.set_ylabel('Quota della somma\ndelle norme (%)')
        ax.set_title(f'{"Feature" if space=="feature" else "Logits"} STEER · S={metric["similarity"]:.3f}',fontsize=11)
        ax.grid(axis='y',alpha=.15);ax.legend(fontsize=9)
    axes[-1].set_xlabel('Intervalli di profondità relativa; gruppo output separato')
    title=f'{row["task"]} · stessi {row["n"]} esempi · '+('validato' if row['status']=='validated' else 'PROVVISORIO')
    fig.suptitle(title,fontsize=12);fig.tight_layout()
    fig.savefig(path,dpi=140);fig.savefig(path.with_suffix('.pdf'));plt.close(fig)



def block_distribution_rows(row):
    """Explicit block mapping, norm shares (%) and B-minus-A differences (pp)."""
    if not row.get('metrics'):
        return []
    result=[]
    for i in range(13):
        output=i==12
        item=dict(bin=i,depth='output' if output else f'{100*i/12:.1f}–{100*(i+1)/12:.1f}%',
                  block_a='ln_post + proj' if output else '0 + stem' if i==0 else str(i),
                  block_b='ln_post + proj' if output else '0–1 + stem' if i==0 else f'{2*i}–{2*i+1}')
        for space in ['feature','logits']:
            metric=row['metrics'][space]
            a,b=100*metric['a'][i],100*metric['b'][i]
            item.update({space+'_a_pct':a,space+'_b_pct':b,space+'_delta_pp':b-a})
        result.append(item)
    return result


def distribution_limits(rows):
    values=[item for row in rows for item in block_distribution_rows(row)]
    absolute=max((v[space+'_'+model+'_pct'] for v in values for space in ['feature','logits'] for model in ['a','b']),default=1.)
    difference=max((abs(v[space+'_delta_pp']) for v in values for space in ['feature','logits']),default=1.)
    return max(absolute,1e-12),max(difference,1e-12)


def plot_block_heatmap(rows,path,difference=False):
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    absolute,delta=distribution_limits(rows)
    fig,axes=plt.subplots(1,2,figsize=(15,7 if difference else 10),layout='constrained')
    image=None
    for ax,space in zip(axes,['feature','logits']):
        matrix=[];labels=[]
        for row in rows:
            blocks=block_distribution_rows(row)
            mark=' †' if row['status']=='provisional' else ''
            if difference:
                matrix.append([b[space+'_delta_pp'] for b in blocks] if blocks else [float('nan')]*13)
                labels.append(row['task']+mark)
            else:
                for model,name in [('a','A'),('b','B')]:
                    matrix.append([b[space+'_'+model+'_pct'] for b in blocks] if blocks else [float('nan')]*13)
                    labels.append(row['task']+mark+' · '+name)
        array=np.array(matrix)
        cmap=plt.get_cmap('RdBu_r' if difference else 'YlGnBu').copy();cmap.set_bad('#dfe4e8')
        options=dict(norm=TwoSlopeNorm(vmin=-delta,vcenter=0,vmax=delta)) if difference else dict(vmin=0,vmax=absolute)
        image=ax.imshow(np.ma.masked_invalid(array),aspect='auto',cmap=cmap,**options)
        ax.set_yticks(range(len(labels)),labels,fontsize=8)
        ax.set_xticks(range(13),[str(i+1) for i in range(12)]+['out'],fontsize=8)
        ax.set_xlabel('12 intervalli di profondità relativa + output',fontsize=9)
        ax.set_title(('Feature' if space=='feature' else 'Logits')+' STEER',fontsize=12)
        step=1 if difference else 2
        for y in range(step,len(labels),step):ax.axhline(y-.5,color='#aeb8bf',linewidth=.5)
        if difference:
            for i,blocks_row in enumerate(rows):
                blocks=block_distribution_rows(blocks_row)
                for j,block in enumerate(blocks):
                    v=block[space+'_delta_pp']
                    ax.text(j,i,f'{v:+.1f}',ha='center',va='center',fontsize=7,
                            color='white' if abs(v)>delta*.55 else '#17293c')
    bar=fig.colorbar(image,ax=list(axes),shrink=.8,pad=.02)
    bar.set_label('Δ B − A (punti percentuali)' if difference else 'Quota della somma delle norme (%)')
    fig.suptitle(('Redistribuzione per blocco: rosso = maggiore quota in ViT-L; blu = maggiore quota in ViT-B' if difference
                  else 'Distribuzione per blocco: A = ViT-B/16, B = ViT-L/14')+'\nTest completo · † provvisorio · grigio = confronto non disponibile',fontsize=12)
    fig.savefig(path,dpi=150);fig.savefig(path.with_suffix('.pdf'));plt.close(fig)


def distribution_table(row,absolute,delta):
    blocks=block_distribution_rows(row)
    if not blocks:return ''
    headers=['Profondità','Gruppo ViT-B/16 (A)','Gruppi ViT-L/14 (B)',
             'Feature A (%)','Feature B (%)','Δ feature (pp)',
             'Logits A (%)','Logits B (%)','Δ logits (pp)']
    text='<div class="scroll"><table><thead><tr>'+''.join('<th>'+escape(h)+'</th>' for h in headers)+'</tr></thead><tbody>'
    def shade(value,limit,signed):
        t=min(1.,abs(value)/limit)
        color=(170,54,54) if signed and value>0 else (36,92,145) if signed else (36,92,113)
        rgb=tuple(round(250+(c-250)*t) for c in color)
        foreground='white' if t>.56 else '#17293c'
        return f'background:rgb{rgb};color:{foreground};text-align:right'
    for block in blocks:
        text+='<tr>'+''.join('<td>'+escape(block[k])+'</td>' for k in ['depth','block_a','block_b'])
        for space in ['feature','logits']:
            for suffix in ['a_pct','b_pct','delta_pp']:
                value=block[space+'_'+suffix];signed=suffix=='delta_pp'
                label=(f'{value:+.2f}' if signed else f'{value:.2f}').replace('.',',')
                text+='<td style="'+shade(value,delta if signed else absolute,signed)+'">'+label+'</td>'
        text+='</tr>'
    text+='<tr><th>Totale</th><td>12 blocchi + output</td><td>24 blocchi + output</td>'
    for space in ['feature','logits']:
        for suffix in ['a_pct','b_pct','delta_pp']:
            value=sum(block[space+'_'+suffix] for block in blocks)
            if abs(value)<1e-10:value=0.
            text+='<td>'+f'{value:.2f}'.replace('.',',')+'</td>'
    return text+'</tr></tbody></table></div>'


def make_comparisons(pairs,root):
    import matplotlib
    matplotlib.use('Agg')
    excluded=svhn_requires_recalculation(root)
    rows=[compare(pairs,task,subset,excluded) for subset in ['full','1','2','5','10','20'] for task in TASKS]
    result=dict(method='1 - sqrt(Jensen-Shannon divergence, log base 2)',bins=12,
        definition='Normalize mean per-group L2 norms, rebin transformer mass to 12 depth bins, retain output separately.',rows=rows)
    directory=root/'profile_similarity';directory.mkdir(exist_ok=True)
    atomic_text(directory/'scores.json',json.dumps(result,indent=2))
    stream=io.StringIO();writer=csv.writer(stream)
    writer.writerow(['dataset','subset','status','n_shared','feature_similarity','logit_similarity','reason'])
    for row in rows:
        writer.writerow([row['task'],row['subset'],row['status'],row['n'],*[row['metrics'].get(s,{}).get('similarity') for s in ['feature','logits']],row['reason']])
    atomic_text(directory/'scores.csv',stream.getvalue())
    full=[r for r in rows if r['subset']=='full']
    distribution_stream=io.StringIO();distribution_writer=csv.writer(distribution_stream)
    distribution_writer.writerow(['dataset','subset','status','depth','block_a','block_b',
        'feature_a_pct','feature_b_pct','feature_delta_pp','logits_a_pct','logits_b_pct','logits_delta_pp'])
    for row in rows:
        for block in block_distribution_rows(row):
            distribution_writer.writerow([row['task'],row['subset'],row['status'],
                *[block[k] for k in ['depth','block_a','block_b','feature_a_pct','feature_b_pct','feature_delta_pp',
                                    'logits_a_pct','logits_b_pct','logits_delta_pp']]])
    atomic_text(directory/'block_distributions.csv',distribution_stream.getvalue())
    figures=[('overview',full,directory/'similarity_full.png'),
             ('block_heatmap',full,directory/'block_distribution_heatmap.png'),
             ('delta_heatmap',full,directory/'block_distribution_delta.png')]
    figures.extend((r['task'],r,directory/f'profile_{r["task"]}.png') for r in full if r['metrics'])
    result['charts']={}
    for key,payload,path in figures:
        digest=hashlib.sha256(json.dumps(dict(version=3,data=payload),sort_keys=True).encode()).hexdigest()
        stamp=path.with_suffix('.signature')
        if not path.exists() or not stamp.exists() or stamp.read_text()!=digest:
            if key=='overview':plot_overview(payload,path)
            elif key=='block_heatmap':plot_block_heatmap(payload,path)
            elif key=='delta_heatmap':plot_block_heatmap(payload,path,difference=True)
            else:plot_profiles(payload,path)
            atomic_text(stamp,digest)
        result['charts'][key]='data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()
    return result


def html_table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def render_section(result):
    if not result:return ''
    score=lambda v:'—' if v is None else f'{v:.3f}'.replace('.',',')
    full=[r for r in result['rows'] if r['subset']=='full']
    text='<section id="profile-similarity" class="card"><h2>Somiglianza della distribuzione dei cambiamenti A/B</h2>'
    text+='<p><strong>A = ViT-B/16; B = ViT-L/14.</strong> Confrontiamo dove il fine-tuning produce cambiamenti lungo la rete. È una proxy basata sulle norme dei contributi STEER, non una misura diretta della conoscenza o della somiglianza semantica delle feature.</p>'
    text+='<p>Per ogni modello normalizziamo la media delle norme L2 dei gruppi affinché la loro somma sia 1. I 12 blocchi di A e i 24 blocchi di B sono confrontati su 12 intervalli di profondità relativa: per B si sommano le quote di due blocchi adiacenti. Il gruppo di output resta separato; lo stem è nel primo gruppo, come nella repository. È un allineamento per profondità, non una corrispondenza appresa tra neuroni o blocchi.</p>'
    text+='<p><strong>Indice S = 1 − √JS(p,q)</strong>, dove JS è la divergenza Jensen–Shannon con logaritmi in base 2. S = 1 significa distribuzioni identiche; S = 0 distribuzioni su gruppi disgiunti. L’indice ignora l’ampiezza totale del cambiamento: misura soltanto la forma del profilo. Le quote non sono percentuali di conoscenza e non costituiscono un’attribuzione additiva: i contributi vettoriali possono cancellarsi.</p>'
    if result.get('charts',{}).get('overview'):
        text+='<img class="chart" alt="Somiglianza dei profili per dataset" src="'+result['charts']['overview']+'">'
    text+=html_table(['Dataset','Stessi esempi','S feature','S logits','Stato'],[
        [r['task'],r['n'] if r['n'] is not None else '—',score(r['metrics'].get('feature',{}).get('similarity')),
         score(r['metrics'].get('logits',{}).get('similarity')),
         'VALIDATO' if r['status']=='validated' else 'PROVVISORIO' if r['status']=='provisional' else 'NON CONFRONTABILE'] for r in full])
    text+='<p>Confronti calcolati solo sugli stessi identificativi di test e sullo stesso sottoinsieme. I valori tratteggiati sono esplorativi perché uno dei due modelli ha verifiche aperte. Le righe grigie non ricevono un punteggio.</p>'
    text+='<h3>Tabella affiancata della distribuzione per blocco</h3>'
    text+='<p>Le quote sono percentuali della somma delle norme, normalizzate separatamente per modello e spazio. Δ = quota di ViT-L meno quota di ViT-B, in <strong>punti percentuali</strong>: rosso indica una maggiore quota in ViT-L, blu una maggiore quota in ViT-B. Le colonne dei gruppi mostrano esplicitamente quali blocchi sono allineati. Heatmap e tabelle del test completo condividono i limiti della scala; nelle tabelle K-per-classe i colori sono locali al relativo confronto.</p>'
    for key,alt in [('block_heatmap','Heatmap delle quote per blocco di A e B'),('delta_heatmap','Heatmap della differenza B meno A per blocco')]:
        if key in result.get('charts',{}):text+='<img class="chart" alt="'+alt+'" src="'+result['charts'][key]+'">'
    absolute,delta=distribution_limits(full)
    for row in full:
        text+='<article class="card"><h3>'+escape(row['task'])+' · distribuzione A/B per blocco</h3>'
        if row['reason']:text+='<p class="warning">'+escape(row['reason'])+'</p>'
        if not row['metrics']:
            text+='<p>NON CONFRONTABILE: nessuna quota viene sostituita con zero.</p></article>'
            continue
        text+='<p><strong>'+('VALIDATO' if row['status']=='validated' else 'PROVVISORIO')+'</strong> · stessi '+str(row['n'])+' esempi · Δ positivo = maggiore quota nel ViT-L.</p>'
        text+=distribution_table(row,absolute,delta)
        if row['task'] in result.get('charts',{}):
            text+='<details><summary>Grafico dei profili · '+escape(row['task'])+'</summary><img class="chart" alt="Distribuzione dei contributi '+escape(row['task'])+'" src="'+result['charts'][row['task']]+'"></details>'
        for subset in ['1','2','5','10','20']:
            chosen=next((r for r in result['rows'] if r['task']==row['task'] and r['subset']==subset),None)
            if chosen and chosen['metrics']:
                text+='<details><summary>Tabella per blocco · '+subset+' esempi per classe · '+('validato' if chosen['status']=='validated' else 'provvisorio')+'</summary>'+distribution_table(chosen,*distribution_limits([chosen]))+'</details>'
        text+='</article>'
    text+='<details><summary>Somiglianza sui sottoinsiemi da 1/2/5/10/20 esempi per classe</summary>'
    for space in ['feature','logits']:
        text+='<h3>'+('Feature' if space=='feature' else 'Logits')+' STEER</h3>'
        rows=[]
        for task in TASKS:
            cells=[task]
            for subset in ['1','2','5','10','20']:
                r=next(r for r in result['rows'] if r['task']==task and r['subset']==subset)
                value=r['metrics'].get(space,{}).get('similarity')
                cells.append(score(value)+(' †' if r['status']=='provisional' and value is not None else ''))
            rows.append(cells)
        text+=html_table(['Dataset','K=1','K=2','K=5','K=10','K=20'],rows)
    text+='<p>† Provvisorio. Trattino: confronto non disponibile o campioni diversi. Anche questi sottoinsiemi sono quelli di valutazione degli stessi checkpoint.</p></details></section>'
    return text


def insert_section(page,result):
    section=render_section(result)
    pattern=r'<section id="profile-similarity".*?</section>'
    if re.search(pattern,page,flags=re.S):
        page=re.sub(pattern,lambda _:section,page,count=1,flags=re.S)
    else:
        for anchor in ['<section id="metric-guide"','<section id="method"','</main>']:
            pos=page.find(anchor)
            if pos>=0:
                page=page[:pos]+section+page[pos:];break
        else:raise ValueError('No HTML insertion point')
    if 'href="#profile-similarity"' not in page:
        page=page.replace('<main>','<main><p><a href="#profile-similarity">Somiglianza A/B dei profili per blocco</a></p>',1)
    return page

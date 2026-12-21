"""Server-rendered NTK results: all numbers remain readable without JavaScript."""
from html import escape

GLOBAL = [('global.linear_feature.l2','Feature STEER L2'),
          ('global.effective_feature.l2','Feature effettive L2'),
          ('global.linear_logits.l2','Logits STEER L2'),
          ('global.effective_logits.l2','Logits effettivi L2')]
BLOCK = [('contribution.feature.l2','Contributo feature L2'),
         ('contribution.feature.rms','Contributo feature RMS'),
         ('contribution.logits.l2','Contributo logits L2'),
         ('contribution.logits.rms','Contributo logits RMS'),
         ('activation.mean.l2','Attivazioni medie L2'),
         ('activation.cls.l2','Attivazioni CLS L2'),
         ('activation.lens_logits.l2','Logit lens L2')]
STATUS={'complete':'COMPLETO · VALIDATO','partial':'PARZIALE',
        'validation_failed':'CALCOLATO · DA VERIFICARE','not_started':'IN ATTESA'}


def number(value):
    return '—' if value is None else format(float(value),'.6g').replace('.',',')


def mean(view,key,index=None):
    value=view.get('metrics',{}).get(key,{}).get('mean')
    if index is None:
        return value if not isinstance(value,list) else None
    return value[index] if isinstance(value,list) and index<len(value) else None


def table(headers,rows):
    head=''.join('<th>'+escape(str(x))+'</th>' for x in headers)
    body=''.join('<tr>'+''.join('<td>'+escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)
    return '<div class="scroll"><table><thead><tr>'+head+'</tr></thead><tbody>'+body+'</tbody></table></div>'


def model_name(arch):
    return 'ViT-B/16' if arch=='vitb16' else 'ViT-L/14'


def overview(data):
    rows=[]
    for key,pair in data.get('pairs',{}).items():
        arch,task=key.split('/')
        view=pair.get('views',{}).get('full',{})
        n=pair.get('n',0);expected=pair.get('expected')
        rows.append([model_name(arch),task,STATUS.get(pair['state'],pair['state']),
                     f'{n}/{expected if expected is not None else "?"}',
                     *[number(mean(view,k)) for k,_ in GLOBAL]])
    content='<section id="static-results" class="static-results"><h2>Risultati disponibili</h2>'
    content+='<p>Le cifre seguenti sono già presenti nel file HTML: non richiedono JavaScript. Ogni valore è la media delle norme per immagine; i dati parziali o da verificare non sono risultati definitivi.</p>'
    content+=table(['Modello','Dataset','Stato','Immagini',*[title for _,title in GLOBAL]],rows)
    content+='<p><a href="#static-details">Vai alle tabelle per blocco e ai sottoinsiemi per classe</a></p></section>'
    return content


def training(data):
    rows=[]
    for t in data.get('training',[]):
        rows.append([model_name(t['arch']),t['task'],number(100*t['zero_shot'])+'%',
            number(100*t['validation'])+'%',number(100*t['test'])+'%',t['best_epoch'],
            f'{t["completed_epochs"]}/{t["epochs"]}'])
    return '<section><h2>Fine-tuning: accuracy dei checkpoint</h2>'+table(
        ['Modello','Dataset','Zero-shot test','NTK validation','NTK test','Epoca migliore','Epoche eseguite'],rows)+'</section>'


def view_table(pair,view):
    rows=[]
    for i,name in enumerate(pair.get('groups',[])):
        rows.append([f'{i} · {name}',*[number(mean(view,k,i)) for k,_ in BLOCK]])
    return table(['Gruppo / blocco',*[title for _,title in BLOCK]],rows)


def details(data):
    content='<section id="static-details"><h2>Tabelle dei residui per blocco</h2>'
    content+='<p>Le colonne dei contributi descrivono gruppi di parametri STEER; quelle delle attivazioni descrivono uscite transformer. L’ultimo gruppo parametrico contiene ln_post e proiezione e non ha un’uscita transformer intermedia.</p>'
    for key,pair in data.get('pairs',{}).items():
        arch,task=key.split('/')
        content+=f'<article class="card"><h3>{model_name(arch)} · {escape(task)}</h3>'
        content+='<p><strong>'+STATUS.get(pair['state'],escape(pair['state']))+'</strong></p>'
        if pair.get('error'):
            content+='<p class="warning"><strong>Verifica non superata: queste misure sono provvisorie.</strong><br>'+escape(pair['error'])+'</p>'
        views=pair.get('views',{})
        view=views.get('full')
        if not view:
            content+='<p>Nessuna misura leggibile per questa coppia.</p></article>'
            continue
        content+=f'<p>Test: {view["n"]}/{view["expected"]} immagini; classi presenti {view["classes_seen"]}/{view["classes_expected"]}.</p>'
        if view.get('chart'):
            content+='<img class="chart" alt="Norme per blocco: '+escape(key)+'" src="'+escape(view['chart'],quote=True)+'">'
        content+=view_table(pair,view)
        subset_rows=[]
        for name in ['1','2','5','10','20']:
            v=views.get(name)
            if v:
                subset_rows.append([name,f'{v["n"]}/{v["expected"]}',f'{v["classes_seen"]}/{v["classes_expected"]}',
                    *[number(mean(v,k)) for k,_ in GLOBAL]])
        content+='<h4>Sottoinsiemi di valutazione: esempi per classe</h4>'
        content+=table(['K','Immagini','Classi',*[title for _,title in GLOBAL]],subset_rows)
        for name in ['1','2','5','10','20']:
            v=views.get(name)
            if not v:continue
            content+=f'<details><summary>{name} esempi per classe · {v["n"]}/{v["expected"]} immagini · tabella per blocco</summary>'
            if pair['state']=='validation_failed':content+='<p class="warning">Misure da verificare, come il test di questa coppia.</p>'
            content+=view_table(pair,v)+'</details>'
        content+='<details><summary>Verifiche di riproducibilità</summary>'
        checks=pair.get('accuracy_checks',{})
        content+=table(['Modello','Accuracy riprodotta','Accuracy checkpoint','Differenza di predizioni'],[
            [label,number(100*c['measured'])+'%',number(100*c['expected'])+'%',c['prediction_difference']]
            for label,c in checks.items()]) if checks else '<p>Verifiche superate; valori di riferimento nel manifest.</p>'
        content+='</details></article>'
    return content+'</section>'



def metric_guide():
    groups = [
        ('Norme e statistiche', [
            ('Residuo D(x)', 'Differenza tra rappresentazione fine-tuned e pretrainata della stessa immagine. Le tabelle riportano la media delle norme calcolate separatamente per ogni immagine.'),
            ('Norma L2', 'Lunghezza del vettore di cambiamento: √Σᵢ Dᵢ². Un valore maggiore indica uno scostamento più grande, non necessariamente un modello migliore.'),
            ('RMS per coordinata', 'L2 / √d, dove d è il numero di coordinate. Riduce l’effetto della dimensionalità; non elimina tutte le differenze di scala tra modelli o dataset.'),
            ('Norma relativa', 'L2 del residuo divisa per la norma della rappresentazione pretrainata, con protezione del denominatore vicino a zero. È adimensionale e può superare 1.'),
            ('Media e fascia P10–P90', 'Nei grafici la linea è la media delle norme; la fascia copre l’80% centrale delle immagini. Descrive variabilità tra immagini, non un intervallo di confidenza.'),
            ('Mediana, deviazione standard, RMS delle norme', 'La mediana è il valore centrale e la deviazione standard misura la dispersione tra immagini. RMS delle norme significa √media(L2²): è una statistica diversa dall’RMS per coordinata.')]),
        ('Le quattro metriche del riepilogo', [
            ('Feature STEER L2', 'Scostamento finale nello spazio delle feature linearizzate, prima della rinormalizzazione finale. I contributi vettoriali dei gruppi STEER si sommano in questo spazio.'),
            ('Feature effettive L2', 'Differenza delle feature dopo le normalizzazioni previste dal checkpoint: misura il cambiamento della rappresentazione effettivamente usata dal classificatore.'),
            ('Logits STEER L2', 'Proiezione del residuo additivo delle feature sulla testa testuale fissa, includendo la scala CLIP. I logits sono punteggi per classe, non probabilità.'),
            ('Logits effettivi L2', 'Differenza dei punteggi realmente prodotti dal classificatore, incluse le rinormalizzazioni. Può differire dalla proiezione additiva STEER.')]),
        ('Come leggere i risultati per blocco', [
            ('Contributo feature / logits', 'Isola tramite JVP i parametri del gruppo indicato e misura il loro contributo all’output finale. Non coincide con la differenza delle attivazioni all’uscita di quel blocco.'),
            ('Attivazioni medie', 'Media dei token all’uscita del blocco, poi norma della differenza fine-tuned/pretraining. Include gli effetti propagati dai blocchi precedenti.'),
            ('Attivazioni CLS', 'Norma della differenza del solo token CLS, che riassume l’immagine. Anche questa misura include il cambiamento accumulato a monte.'),
            ('Tutti i token / Frobenius', 'Norma della differenza dell’intero tensore token × feature. L’RMS corrispondente divide per la radice del numero totale di coordinate.'),
            ('Logit lens', 'Legge il CLS intermedio usando layer norm, proiezione e testa testuale del pretraining. È una lettura diagnostica: non è un classificatore addestrato per ciascun blocco.'),
            ('Gruppi STEER', 'Il gruppo 0 comprende stem e primo transformer block; il gruppo output contiene ln_post e proiezione. In totale: 13 gruppi per ViT-B/16 e 25 per ViT-L/14.')]),
        ('Diagnostica e limiti di interpretazione', [
            ('Coseno e cancellazione', 'Il coseno misura l’allineamento tra contributi. Il rapporto ‖Σ d_g‖ / Σ‖d_g‖ indica quanto si cancellano: vicino a 0 significa forte cancellazione, vicino a 1 poca.'),
            ('Errori di ricostruzione e readout', 'I primi verificano che i contributi ricostruiscano il residuo globale. L’errore di linearizzazione del readout confronta la sua approssimazione al primo ordine con i logits effettivi.'),
            ('Accuracy e verifiche', 'L’accuracy è la quota di immagini classificate correttamente, distinta dalle norme dei residui. Lo scarto rispetto al checkpoint è un controllo di riproducibilità.'),
            ('K esempi per classe e stato', 'K = 1, 2, 5, 10, 20 seleziona sottoinsiemi annidati di valutazione degli stessi checkpoint. PARZIALE indica copertura incompleta; DA VERIFICARE indica controlli non superati. Una norma elevata non dimostra da sola dove risieda la conoscenza.')])]
    content='<section id="metric-guide" class="card"><h2>Come leggere le metriche</h2>'
    for title, entries in groups:
        content+='<h3 style="font-size:16px">'+escape(title)+'</h3><dl>'
        for name, description in entries:
            content+='<dt style="font-weight:650">'+escape(name)+'</dt><dd style="margin:0 0 10px 0">'+escape(description)+'</dd>'
        content+='</dl>'
    return content+'</section>'


def insert_refract_top4(page):
    """Preserve the separately updated ReFract experiment across NTK refreshes."""
    from pathlib import Path
    import re
    source = Path(__file__).resolve().parents[1] / 'results/refract_top4_section.html'
    if not source.is_file():
        return page
    section = source.read_text()
    page = re.sub(r'<section id="refract-top4".*?</section>', '', page, flags=re.S)
    return page.replace('<section id="metric-guide"', section + '<section id="metric-guide"', 1)


def insert_metric_guide(page):
    """Idempotently add explanations to an existing HTML without recomputation."""
    import re
    guide=metric_guide()
    pattern=r'<section id="metric-guide".*?</section>'
    if re.search(pattern,page,flags=re.S):
        page=re.sub(pattern,lambda _:guide,page,count=1,flags=re.S)
    else:
        for anchor in ('<section id="static-details">','<section id="method">','</main>'):
            if anchor in page:
                page=page.replace(anchor,guide+anchor,1)
                break
        else:
            raise ValueError('No insertion point found in HTML')
    if 'href="#metric-guide"' not in page:
        if 'href="#static-details"' in page:
            page=page.replace('<a href="#static-details">','<a href="#metric-guide">Guida alle metriche</a> · <a href="#static-details">',1)
        else:
            page=page.replace('<main>','<main><p><a href="#metric-guide">Guida alle metriche</a></p>',1)
    return insert_refract_top4(page)


def standalone(data):
    from ntk_profile_similarity import render_section
    css='''body{margin:0;background:#f2f5f8;color:#17293c;font:14px/1.6 system-ui,sans-serif}header{background:#142d42;color:white;padding:28px 4vw}header p{color:#cadbe6}h1{font-size:30px;margin:6px 0}main{padding:24px 4vw}section{margin-bottom:32px}.card,.static-results{background:white;border:1px solid #dce4eb;border-radius:12px;padding:20px;margin-top:20px}h2{font-size:22px}h3{font-size:20px;margin-top:0}table{border-collapse:collapse;width:100%;font-size:12px}th,td{padding:8px 10px;border:1px solid #dce4eb;text-align:right;white-space:nowrap}th{background:#e8eef2}td:first-child,th:first-child{text-align:left}.scroll{overflow-x:auto}.chart{display:block;width:100%;max-width:1250px;height:auto;margin:15px auto}.warning{background:#fff0d6;border-left:4px solid #b47615;padding:12px}details{margin-top:15px}summary{cursor:pointer;font-weight:650}a{color:#08748a}nav a{margin-right:20px}footer{margin-top:30px;color:#536579;font-size:12px}@media print{.card{break-inside:avoid}details{display:block}main{padding:0}body{background:white}}'''
    stamp=escape(str(data.get('updated','')))
    page = '<!doctype html><html lang="it"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NTK · Risultati disponibili</title><style>'+css+'</style></head><body><header><div>DATACOMP XL / NTK / VISION8</div><h1>Risultati disponibili</h1><p>Snapshot: '+stamp+'</p><p>Tabelle e grafici incorporati. Funziona anche con JavaScript disattivato.</p></header><main><nav><a href="#static-results">Riepilogo numerico</a><a href="#static-details">Risultati per blocco</a><a href="#metric-guide">Guida alle metriche</a></nav>'+overview(data)+training(data)+render_section(data.get('profile_comparison'))+metric_guide()+details(data)+'<footer><strong>Metodo.</strong> Norme per immagine, poi media. Decomposizione originale STEER: stem nel primo gruppo e output nell’ultimo. I logits additivi precedono la rinormalizzazione; quelli effettivi includono il readout del classificatore. I sottoinsiemi K-per-classe sono annidati sul test, seed 42, e non rappresentano training few-shot. Una norma elevata indica cambiamento, non misura da sola la conoscenza. I confronti tra dataset e architetture richiedono attenzione a dimensioni, classi e copertura. Le righe da verificare non sono risultati definitivi.</footer></main></body></html>'

    return insert_refract_top4(page)

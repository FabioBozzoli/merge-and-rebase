# Costi di linear probing, knowledge distillation e REFRACT

Il runner `scripts/benchmark_costs.py` confronta le implementazioni **vision**
attuali del repository. REFRACT è chiamato `steer` nel codice. Ogni run usa un
processo nuovo e una sola GPU. Non modifica i sorgenti dei metodi: aggiunge i punti
di misura in memoria durante l'importazione dei moduli.

## Avvio

Dalla radice del repository, su un nodo GPU con dataset e pesi disponibili:

```bash
.venv/bin/python scripts/benchmark_costs.py \
  --config configs/vision8_steer_vitb16_rn50.json \
  --tasks Cars,DTD,EuroSAT \
  --shots 10 --seeds 33,42,54 --repeats 3 \
  --epochs 50 --batch-size 16 --device cuda:0 --dtype fp32 \
  --output results/costs_vitb_rn50_k10
```

La directory di output deve essere nuova. Controllare i percorsi `tuned_ckpts`
nel config: quelli dell'esempio puntano al filesystem del cluster. Il runner
conserva modelli, checkpoint, regime, granularità e iperparametri di REFRACT del
config. Imposta alpha fisso (valore del config), disattiva alpha search e probing
aggiuntivo su REFRACT. Per cambiare K, ripetere il comando con un nuovo output.

Per verificare prima una sola combinazione:

```bash
.venv/bin/python scripts/benchmark_costs.py \
  --config configs/vision8_steer_vitb16_rn50.json \
  --tasks DTD --shots 1 --seeds 33 --repeats 1 --epochs 1 \
  --output results/costs_smoke
```

Il default esegue `source_forward`, `linear_probe`, `kd`, `refract_cold`,
`refract_warm`. Selezionare un sottoinsieme con `--methods`, separato da virgole.
`refract_warm` richiede `refract_cold`. L'ordine degli altri metodi cambia in modo
riproducibile tra ripetizioni; cold precede warm. Non avviare altri job sulla
stessa GPU durante il confronto. Nessun job viene sottomesso automaticamente.

## Protocollo

- Stessi source/target e checkpoint source; stessa precisione, batch size e split.
- Stessi esempi di supporto, selezionati con la funzione di KD che replica REFRACT,
  inclusi i pool di 50 immagini/classe di MNIST/SVHN. Il runner adegua a questo
  criterio il loader del linear probing; non cambia l'entrypoint originale.
- LP allena la testa a backbone congelato; KD allena la torre visuale dello
  student. **KD precalcola i logits del teacher una volta** e li mantiene in RAM.
  LP segue l'implementazione attuale: ricalcola le feature a ogni epoca.
- LP e KD usano lo stesso numero di epoche, validazione a ogni epoca, risultato
  dell'ultima epoca. LP valuta il test solo all'inizio e alla fine. Nessuna
  selezione di iperparametri sul test. LR di default: LP 1e-3, KD 1e-5; modificabili.
- REFRACT cold usa una cache nuova sotto l'output, distinta per task/seed/repeat;
  warm riusa esattamente quella cache in un processo nuovo. Non cancella o usa le
  cache di feature di produzione. Le cache testuali dell’evaluator sono isolate per run. Un warm che ricalcola feature fa fallire l'esperimento.
  "Cold" riguarda la cache di feature, **non** la page cache del sistema operativo
  né la cache di download di dataset e pesi.
- Il forward source isolato usa input sintetico alla risoluzione nativa, senza
  preprocessing, trasferimenti o backward. Scarta 3 batch iniziali e misura 30
  batch; modificabili con `--warmup` e `--forward-batches`.

## Metriche e output

`runs.csv` contiene una riga per task/seed/repeat/metodo:

- accuracy finale, tempo dell'intero subprocess e GPU-ore allocate (1 GPU);
- tempo della pipeline (esclude gli import iniziali), training esclusa valutazione,
  estrazione, precalcolo teacher e fitting con diagnostiche;
- numero di batch e tempo medio per batch di training/estrazione, inclusi i primi
  batch e gli overhead del ciclo: totale sincronizzato diviso numero di batch;
- picco VRAM allocata e riservata da PyTorch, picco RAM e byte della cache REFRACT.

Ogni run salva `config.json`, `console.log`, `metrics.json` e i riepiloghi originali
in `run_logs/`. `metrics.json` include:

- tempi inclusivi/esclusivi e picchi di memoria per fase, con record per epoca;
- statistiche batch: media, deviazione standard campionaria, mediana e p95,
  raggruppate per operazione e batch size effettiva. Gli ultimi batch piccoli
  restano separati. Il warm-up si scarta solo da queste statistiche, non dai costi
  totali né dai conteggi;
- conteggi di immagini processate, con ripetizioni, per training, teacher,
  estrazione, forward source e JVP source (completo/per blocco) dove applicabile;
- curva accuracy di validazione rispetto a tempo trascorso e tempo di training;
- modello GPU, versione Torch/CUDA, thread CPU e config risolta.

`host_dispatch_seconds` misura tempo host: su CUDA può escludere lavoro ancora
asincrono. `cuda_stream_span_seconds` usa eventi CUDA senza sincronizzare ogni
batch: misura l'intervallo sullo stream, può includere attese del codice host e
non è una somma dei soli kernel. I tempi per fase sincronizzano CUDA all'ingresso
e all'uscita. Le fasi annidate **non vanno sommate usando i tempi inclusivi**.
Il picco complessivo viene conservato anche quando i contatori si resettano alle
transizioni. I picchi per fase includono i modelli/tensori già residenti.

La RAM è campionata ogni 20 ms sommando RSS del processo e dei worker DataLoader:
può perdere picchi brevi e contare pagine condivise più volte. La VRAM è quella
dell'allocator PyTorch; non include tutto il consumo del driver/librerie esterne.
La GPU deve essere dedicata per un confronto riproducibile.

`per_seed.json` aggrega le ripetizioni dello stesso seed; `aggregate.json` riporta
media/std/mediana/p95 delle medie per seed, separatamente per dataset/metodo.
`paired_ratios.json` confronta KD/REFRACT per stessa combinazione task/seed/repeat,
sia cold sia warm, per tempi e memoria. Un rapporto >1 indica KD più onerosa per
quella metrica. Per il report mostrare accuracy accanto al costo e separare la
variabilità tra seed da quella temporale tra ripetizioni.

## Interpretazione e limiti

Il confronto misura il costo delle pipeline attuali. REFRACT estrae feature anche
oltre il support set e sul test per le sue diagnostiche; KD precalcola il teacher
solo sul support. I conteggi di immagini e i tempi separati rendono questa
asimmetria visibile. `fitting_and_diagnostics_seconds` include conversioni e
metriche diagnostiche; `fit_kernel_seconds` copre le funzioni strumentate di
fitting, non ogni operazione aritmetica in `prepare`.

I tempi end-to-end includono caricamento, valutazioni e scrittura dei log/cache.
Non includono download preparati prima del job, training precedente del source,
ricerca di iperparametri o serializzazione di un modello finale: gli entrypoint
usati non esportano tutti un artefatto finale confrontabile. La dimensione della
cache teacher in RAM concorre al picco RSS; `feature_cache_bytes` misura solo i
file di feature persistenti di REFRACT, non la dimensione del modello.

La strumentazione aggiunge overhead (eventi, timer, sincronizzazioni di fase e
campionamento). Il forward sintetico è un microbenchmark, non una misura di
latenza dell'intera pipeline. Il rapporto estrazione/forward non è il puro costo
aggiuntivo dei residui: estrazione comprende più passaggi, JVP, cattura delle
attivazioni, trasferimenti e concatenazioni. Non sottrarre questi numeri come se
fossero due esecuzioni identiche.

L'esperimento non assume che KD sia più costosa in ogni metrica: REFRACT cold può
avere picchi RAM o tempi di estrazione elevati. Per confrontare costi a qualità
simile, usare la curva **di validazione**, quindi riportare l'accuracy test finale.
Il runner produce i dati delle curve e i rapporti, non grafici o costi monetari.

## Verifica locale

```bash
.venv/bin/python -m pytest tests/test_benchmark_costs.py -q
.venv/bin/ruff check scripts/benchmark_costs.py tests/test_benchmark_costs.py
```

I test CPU controllano equivalenza numerica del probing strumentato, conteggi dei
batch, separazione training/evaluation, precalcolo teacher unico, equivalenza
dell’estrazione standard e con JVP, isolamento delle config e conservazione
dei picchi attraverso reset annidati. Le misure GPU richiedono una run sul cluster.

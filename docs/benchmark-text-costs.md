# Cost measurements: T5 → T5-large e T5 → RoBERTa

Runner: `python -m scripts.benchmark_text_costs --config configs/benchmark_text_costs.json --output results/text_costs/manual_run`.
L'output deve essere nuovo. Per il cluster: `sbatch --dependency=afterany:<jobids> scripts/run_text_costs.sbatch`.

Quando è ancora in coda l'audit che sottomette retry, si sottomette invece
`scripts/dispatch_text_costs.sbatch` con dipendenza `afterany` da tutti i job attuali,
audit incluso. Dopo l'audit, il dispatcher sottomette il benchmark GPU con ulteriore
dipendenza da tutti i job utente allora presenti (inclusi i retry). Non attende
occupando una GPU. Il record `.log/text_costs_dispatch_<id>.json` contiene l'ID
del benchmark e il suo output. `afterany` attende la conclusione anche dei job falliti.

Il protocollo predefinito usa MNLI train, 200 esempi per classe (600 totali), seed 33,
selezionati con `_few_shot` dai primi 4000 esempi validi. Entrambi i setting
usano gli stessi esempi e il checkpoint NTK T5-base MNLI convertito. A e il target
T5-large sono **encoder-only**, coerentemente con questo checkpoint. Il target
cross-architecture è `FacebookAI/roberta-base`. Le sequenze sono coppie premise/hypothesis,
tokenizzate con il tokenizer di ciascun modello, troncate a 256 e padded per batch.

Entrambi i setting girano sequenzialmente nella stessa allocazione GPU. Batch size 8,
forward FP32, TF32 disabilitato, 5 ripetizioni. Prima di ogni ripetizione si eseguono
5 batch reali di warm-up, esclusi dai risultati. Il fitting completo riceve un warm-up
separato sul support set effettivo prima della prima misura di ogni setting.
Non vengono lette/scritte cache di feature. I modelli/dataset provengono dalla cache
HF esistente; il job Slurm usa modalità offline per non includere download.

## Regioni misurate

- **Residual extraction (ms/example)**: forward base di A, JVP completo,
  un JVP per ciascun gruppo di parametri, mascheramento e assemblaggio dei residui.
  Si usa `LinearizedModule` della produzione. Per T5-base encoder ci sono 12 blocchi
  transformer e un gruppo output: **13 JVP mascherati + 1 JVP completo**, oltre al
  forward base. Il numero reale viene registrato; non va confuso con 12+1 JVP.
- **Feature extraction (ms/example)**: singolo forward di B con installazione/rimozione
  degli hook, pooling dei blocchi e feature finale. Tutte le feature sono raccolte
  nello stesso forward. Per T5 l'attenzione è eager; anche RoBERTa usa eager.
- **Ridge fitting, total (s)**: conversione delle feature CPU in float64, Stage 1,
  pseudoinversa della testa B, costruzione dei target per blocco, raggruppamento
  concat delle feature B e fitting di tutti i ridge Stage 2. È il costo complessivo
  del fitting, senza normalizzazione per esempio/blocco. Il campo separato
  `ridge_stage2_solver_s` permette di riportare anche il solo fitting dei ridge
  Stage 2, escludendo la preparazione e Stage 1.

Il fitting usa le funzioni della produzione e gira su CPU float64 con 8 thread,
come `steer_text.prepare`. Stage 1 usa regolarizzazione transported con lambda 1;
Stage 2 usa smoothed_residual, rho 0.9, lambda 1. T5-large raggruppa i suoi 24 blocchi
in 12 gruppi concat; RoBERTa-base ha già 12 blocchi. In entrambi i casi si fittano
13 regressori, incluso il gruppo output. La testa B è nearest-class-mean cosine,
costruita sulle feature del support set; i layer intermedi non addestrati della
testa RoBERTa sono neutralizzati come nel builder del repository. La costruzione
della testa è setup separato, escluso dai timer ridge.

I timer sono wall-clock con sincronizzazione CUDA prima e dopo ogni regione.
Input già sul device; trasferimenti CPU/GPU, caricamento, tokenizzazione,
controlli numerici e scrittura dei risultati sono esclusi. La somma dei residui
per blocco viene verificata contro il delta completo su tutti i batch.
Le metriche per esempio sono tempo totale diviso numero effettivo di esempi,
non medie non pesate dei batch; anche l'ultimo batch parziale viene incluso.

## Output

- `table.md`: tabella pronta con media ± deviazione standard campionaria delle ripetizioni.
- `runs.csv`, `runs.json`, `summary.json`: risultati individuali e aggregati.
- `*_batches.json`: tempi e conteggi per batch, token reali, lunghezze padded,
  errore della decomposizione. Le lunghezze effettive differiscono tra tokenizer.
- `config.json`, `hardware.json`, `support.json`, `source_conversion.json`:
  configurazione, GPU/host/versioni, indici e hash degli esempi, provenienza del checkpoint.

I numeri sono costi ammortizzati al batch size dichiarato, non latenza a batch 1.
Le deviazioni standard descrivono ripetizioni temporali dello stesso support set,
non variabilità tra seed. Queste misure riguardano il support set, non l'estrazione
di train/test aggiuntivi eseguita dall'evaluator completo.

Verifica CPU con modelli piccoli, senza download:

```bash
PYTHONPATH=src:. .venv/bin/python -m pytest tests/test_benchmark_text_costs.py -q
.venv/bin/ruff check scripts/benchmark_text_costs.py tests/test_benchmark_text_costs.py
bash -n scripts/run_text_costs.sbatch
```

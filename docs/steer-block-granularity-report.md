# Report: granularità dei blocchi nel metodo `steer`

## 1. Obiettivo

Il metodo `steer` trasferisce l'effetto del fine-tuning da un encoder visuale sorgente `A` a un encoder target `B`. Nel regime lineare, il task vector della sorgente viene linearizzato tramite JVP e scomposto in contributi locali. Ogni contributo viene trasformato nello spazio delle feature di `B` e predetto dalle attivazioni del blocco corrispondente del target mediante ridge regression.

L'implementazione originale usava una granularità intermedia: un blocco per residual block del transformer, più un blocco finale. Sono state aggiunte due configurazioni estreme:

- `block_granularity="linear"`: granularità massima, un blocco per trasformazione lineare;
- `block_granularity="model"`: granularità minima, un unico blocco per tutto l'encoder visuale.

Il comportamento originale rimane disponibile come `block_granularity="residual"` ed è ancora il default. In questo modo le configurazioni preesistenti non cambiano comportamento.

I casi sperimentali considerati sono:

1. `ViT-B-16 → ViT-B-16`, con sorgente `datacomp_xl_s13b_b90k` e target `laion2b_s34b_b88k`;
2. `ViT-B-16 → ViT-L-14`, con sorgente e target `datacomp_xl_s13b_b90k`.

## 2. Architetture e conteggio dei blocchi

Le proprietà rilevate direttamente dai modelli OpenCLIP sono:

| Modello | Transformer layer | Larghezza nascosta | Dimensione embedding finale | Tensori di parametri visuali | Blocchi residual | Siti lineari |
|---|---:|---:|---:|---:|---:|---:|
| `ViT-B-16` | 12 | 768 | 512 | 152 | 13 | 50 |
| `ViT-L-14` | 24 | 1024 | 768 | 296 | 25 | 98 |

Il conteggio residual include il blocco finale di output:

```text
ViT-B-16: 12 residual block + 1 output = 13 blocchi
ViT-L-14: 24 residual block + 1 output = 25 blocchi
```

Il conteggio lineare segue invece la formula:

```text
1 stem + 4 trasformazioni per transformer layer + 1 output
```

Di conseguenza:

```text
ViT-B-16: 1 + 4 × 12 + 1 = 50 siti lineari
ViT-L-14: 1 + 4 × 24 + 1 = 98 siti lineari
```

La sorgente è sempre `ViT-B-16`, quindi il numero di target di correzione prodotti dalla decomposizione è:

| Granularità | Blocchi sorgente usati dal metodo |
|---|---:|
| `model` | 1 |
| `residual` | 13 |
| `linear` | 50 |

Il target può esporre 50 siti (`ViT-B-16`) oppure 98 siti (`ViT-L-14`). Nel caso cross-architecture, i 98 siti del target vengono raggruppati nei 50 gruppi richiesti dai blocchi della sorgente.

## 3. Flusso comune alle due granularità

Siano:

- `f_A(x)` la feature del modello sorgente pretrained;
- `Δ_A(x)` la variazione linearizzata causata dal fine-tuning della sorgente;
- `f_B(x)` la feature del target;
- `W_A` e `W_B` le teste di classificazione zero-shot;
- `S` il support set few-shot.

Stage 1 calcola una trasformazione head-aware partendo dalla differenza nei logit:

```text
R = (f_A(S) + Δ_A(S)) W_Aᵀ - f_B(S) W_Bᵀ
L = pinv(Δ_A(S)) R
```

Con la regolarizzazione prevista dall'implementazione, `L` viene poi riportata nello spazio delle feature del target tramite `pinv(W_B)`. Per ogni blocco sorgente `k`, il target locale è:

```text
T_k = Δ_A,k(S) L pinv(W_B)ᵀ
```

Stage 2 apprende una ridge distinta per ogni blocco:

```text
C_k = ridge(X_B,k(S), T_k)
```

dove `X_B,k` è l'attivazione del target associata al blocco `k`. Durante l'inferenza, la correzione complessiva è:

```text
correction(x) = Σ_k X_B,k(x) C_k
output(x) = normalize(f_B(x)) + α · correction(x)
```

Con `block_ridge_mode="smoothed_residual"`, il target della ridge corrente include inoltre una frazione `rho` dell'errore lasciato dai blocchi precedenti. L'ordine dei blocchi è quindi significativo e segue l'ordine di esecuzione del modello.

### 3.1 `block_group_strategy` e `block_ridge_mode` non sono la stessa scelta

I due parametri intervengono in fasi diverse:

- `block_group_strategy` stabilisce come combinare più attivazioni del target quando il target è più profondo della sorgente;
- `block_ridge_mode` stabilisce come fittare le ridge dopo che le attivazioni sono già state raggruppate.

Il default di `block_group_strategy` è `concat`. I valori supportati sono:

```text
concat  → concatena le feature lungo la dimensione delle feature
sum_avg → calcola la media delle feature appartenenti allo stesso gruppo
```

Nel trasferimento B-16→B-16 il mapping è uno-a-uno, quindi le due strategie producono lo stesso tensore. Nella granularità `model` esiste un solo blocco finale e il parametro non viene usato. Diventa una scelta effettiva nel trasferimento B-16→L-14 con granularità `linear` o `residual`.

`block_ridge_mode` supporta invece:

```text
independent       → ogni ridge è fittata solamente sul proprio target locale
smoothed_residual → il target include rho volte il residuo trasmesso dai blocchi precedenti
```

I config e gli sbatch forniti in questo report usano `block_group_strategy="concat"` e `block_ridge_mode="independent"`. Di conseguenza `rho` non partecipa al calcolo.

## 4. Granularità massima: `linear`

### 4.1 Partizionamento della sorgente

I 152 tensori di parametri visuali di `ViT-B-16` vengono assegnati in modo esaustivo a 50 blocchi. Nessun parametro viene escluso dalla decomposizione JVP.

La struttura dei blocchi è:

| ID blocco | Contenuto principale | Parametri accessori assegnati |
|---:|---|---|
| 0 | `conv1` | `class_embedding`, `positional_embedding`, `ln_pre` |
| `1 + 4i` | QKV packed del layer `i` | `ln_1` dello stesso layer |
| `2 + 4i` | attention `out_proj` del layer `i` | bias della stessa proiezione |
| `3 + 4i` | MLP `c_fc` del layer `i` | `ln_2` dello stesso layer |
| `4 + 4i` | MLP `c_proj` del layer `i` | bias della stessa proiezione |
| 49 | proiezione visuale finale `proj` | `ln_post` |

dove `i = 0, ..., 11`.

Peso e bias di un operatore restano nello stesso blocco. LayerNorm ed embedding non hanno un sito lineare autonomo dal quale ottenere un'attivazione confrontabile: vengono quindi associati all'operatore lineare semanticamente successivo. Questa scelta garantisce contemporaneamente:

- copertura di tutti i parametri;
- decomposizione JVP additiva;
- un'attivazione target ben definita per ogni blocco;
- numero di blocchi contenuto rispetto a una decomposizione per singolo tensore.

### 4.2 Scelta per QKV

Q, K e V sono trattati come un solo blocco. In OpenCLIP/PyTorch `MultiheadAttention` li memorizza infatti in una matrice packed `in_proj_weight`, con un eventuale `in_proj_bias`. Separarli avrebbe richiesto di suddividere artificialmente la matrice in tre sotto-parametri e di modificare anche il percorso JVP.

Con QKV packed si ottengono quattro blocchi per transformer layer:

1. QKV;
2. attention output projection;
3. MLP expansion (`c_fc`);
4. MLP projection (`c_proj`).

Se Q, K e V fossero separati, la granularità teorica salirebbe a:

```text
1 + 6 × 12 + 1 = 74 blocchi per ViT-B-16
```

Questa variante non è stata implementata perché non corrisponde alla struttura reale dei parametri del modello e aumenterebbe ulteriormente il costo delle JVP.

### 4.3 Attivazioni catturate nel target

Ogni blocco ha una corrispondente attivazione target:

| Sito | Attivazione usata |
|---|---|
| `conv1` | output convoluzionale con global average pooling spaziale |
| QKV packed | input della `MultiheadAttention`, catturato con un pre-hook |
| attention `out_proj` | output della `MultiheadAttention`, catturato con un post-hook |
| MLP `c_fc` | output espanso della prima proiezione MLP |
| MLP `c_proj` | output della seconda proiezione MLP |
| `proj` finale | embedding visuale finale L2-normalizzato |

La gestione speciale della `MultiheadAttention` è necessaria perché PyTorch applica `out_proj` funzionalmente: un normale forward hook registrato sul modulo figlio `out_proj` non viene eseguito. Per questo motivo QKV viene osservato all'ingresso dell'attenzione e `out_proj` all'uscita del modulo attention completo.

Le attivazioni token-wise vengono mediate sui token. Le mappe convoluzionali vengono mediate sulle dimensioni spaziali. È stato verificato con un forward reale di `ViT-B-16`, batch size 2, che tutti i 50 siti producano tensori con la dimensione batch corretta.

Le larghezze osservate su `ViT-B-16` sono:

```text
conv1 / attention / c_proj: 768
c_fc:                         3072
embedding finale:             512
```

Per `ViT-L-14` sono:

```text
conv1 / attention / c_proj: 1024
c_fc:                        4096
embedding finale:             768
```

Ogni blocco possiede una ridge indipendente, quindi non è necessario che tutti gli input abbiano la stessa larghezza.

### 4.4 Caso `ViT-B-16 → ViT-B-16`

Entrambi i modelli espongono 50 siti. La corrispondenza è uno-a-uno:

```text
50 blocchi sorgente → 50 attivazioni target → 50 ridge
```

Non viene applicato alcun raggruppamento. `block_group_size` vale `1.0`.

Dato che il target ha embedding dimension 512, ogni ridge produce una correzione di dimensione 512. Le matrici di regressione hanno, a seconda del sito, forme equivalenti a:

```text
768  × 512   per attention e proiezioni hidden-size
3072 × 512   per c_fc
512  × 512   per la proiezione finale
```

### 4.5 Caso `ViT-B-16 → ViT-L-14`

La sorgente ha 12 transformer layer e 50 blocchi lineari; il target ha 24 layer e 98 siti lineari. Non è corretto concatenare semplicemente siti consecutivi, perché si rischierebbe di mescolare attivazioni semanticamente diverse e con larghezze incompatibili.

È stato quindi implementato un raggruppamento per ruolo. Per ogni layer sorgente `i`, vengono associati i layer target `2i` e `2i+1`, mantenendo separati i quattro tipi di operatore:

```text
source layer i / QKV       ← target layer 2i / QKV       + target layer 2i+1 / QKV
source layer i / out_proj  ← target layer 2i / out_proj  + target layer 2i+1 / out_proj
source layer i / c_fc      ← target layer 2i / c_fc      + target layer 2i+1 / c_fc
source layer i / c_proj    ← target layer 2i / c_proj    + target layer 2i+1 / c_proj
```

Stem e output finale restano singleton:

```text
source conv1 ← target conv1
source proj  ← target proj
```

Con `block_group_strategy="concat"`, usato nei config forniti, le coppie di attivazioni vengono concatenate. Si ottiene:

```text
98 siti target grezzi → 50 gruppi target → 50 ridge
```

Le principali dimensioni di input delle ridge sono:

```text
stem:                   1024
attention / c_proj:     2 × 1024 = 2048
c_fc:                   2 × 4096 = 8192
output finale:           768
```

Ogni ridge produce una correzione nell'embedding space di `ViT-L-14`, quindi l'output ha sempre dimensione 768.

È disponibile anche `block_group_strategy="sum_avg"`. In quel caso le due attivazioni dello stesso ruolo vengono mediate e la dimensione resta rispettivamente 1024 o 4096. `concat` conserva più informazione, al prezzo di coefficienti ridge più grandi e maggiore memoria.

Il valore diagnostico `block_group_size` è `98 / 50 = 1.96`, perché stem e output non sono duplicati. All'interno del transformer, il fattore effettivo è esattamente 2.

### 4.6 Costo computazionale

Per ogni batch della sorgente vengono eseguiti:

- un forward pretrained per `f_A`;
- una JVP completa per `Δ_A`;
- 50 JVP mascherate, una per blocco lineare.

Il numero di JVP dipende dalla sorgente, quindi resta 50 sia per `ViT-B-16 → ViT-B-16` sia per `ViT-B-16 → ViT-L-14`.

Rispetto alla granularità residual, che usa 13 blocchi sorgente, la granularità lineare richiede circa `50 / 13 ≈ 3.85` volte più JVP locali. Il costo effettivo dipende anche da I/O, target forward e ridge fitting.

## 5. Granularità minima: `model`

### 5.1 Partizionamento

Tutti i 152 tensori di parametri visuali di `ViT-B-16` vengono assegnati allo stesso block ID:

```text
block_id(parameter) = 0 per ogni parametro
```

La decomposizione produce quindi:

```text
Δ_A,0(x) = Δ_A(x)
```

Non esistono blocchi locali intermedi. La singola correzione target viene costruita dall'intero task vector linearizzato della sorgente.

### 5.2 Attivazione target

Il target espone un solo blocco, costituito dall'embedding visuale finale L2-normalizzato:

```text
X_B,0(x) = normalize(f_B(x))
```

Non vengono installati hook intermedi. Questo riduce sia l'overhead sia la quantità di feature salvate in cache.

### 5.3 Numero e forma delle ridge

In entrambi i trasferimenti viene fittata una sola ridge:

| Trasferimento | Blocchi sorgente | Blocchi target | Forma principale del coefficiente |
|---|---:|---:|---:|
| `ViT-B-16 → ViT-B-16` | 1 | 1 | `512 × 512` |
| `ViT-B-16 → ViT-L-14` | 1 | 1 | `768 × 768` |

Nel caso cross-architecture, Stage 1 trasforma il delta sorgente di dimensione 512 nella feature space target di dimensione 768 prima del fitting della ridge.

Con un solo blocco, `block_ridge_mode="smoothed_residual"` e `block_ridge_mode="independent"` sono equivalenti: non esiste un blocco precedente dal quale propagare un residuo.

Dal punto di vista strutturale, questa modalità è vicina a `global_ridge`, ma attraversa intenzionalmente lo stesso percorso `block_ridge` delle altre granularità. Questo permette un confronto controllato nel quale cambiano il numero di blocchi e le feature locali, non l'orchestrazione dell'esperimento.

### 5.4 Costo computazionale

Per ogni batch viene eseguita una sola JVP mascherata, che coincide con la perturbazione dell'intero modello. Rispetto alla granularità lineare:

```text
1 blocco contro 50 blocchi
```

È quindi la variante meno costosa in termini di decomposizione, memoria della cache e numero di regressioni.

## 6. Cache e compatibilità

La granularità è inclusa nel path della cache. Il layout è:

```text
<feature_cache_dir>/<source>_to_<target>/<task>/<regime>_<granularity>/<split>/
```

Esempi:

```text
.../GTSRB/linear_linear/train/
.../GTSRB/linear_model/train/
```

Questo impedisce che una cache residual, lineare o model venga caricata con una configurazione incompatibile. I config forniti usano inoltre directory radice distinte per architettura e granularità.

`block_granularity="residual"` conserva il vecchio path `linear/`, in modo che le cache preesistenti rimangano riutilizzabili.

## 7. Configurazioni fornite

| File | Trasferimento | Granularità | Blocchi sorgente | Siti target grezzi | Gruppi/ridge finali |
|---|---|---|---:|---:|---:|
| `configs/vision8_steer_block_linear.json` | B-16 → B-16 | `linear` | 50 | 50 | 50 |
| `configs/vision8_steer_block_linear_vitb_vitl.json` | B-16 → L-14 | `linear` | 50 | 98 | 50 |
| `configs/vision8_steer_block_model.json` | B-16 → B-16 | `model` | 1 | 1 | 1 |
| `configs/vision8_steer_block_model_vitb_vitl.json` | B-16 → L-14 | `model` | 1 | 1 | 1 |

I config contengono tutti gli otto checkpoint Vision8 e usano Stage 2 `block_ridge`, `block_group_strategy="concat"`, `block_ridge_mode="independent"` e ricerca di `alpha` fra 0 e 2. Il valore `few_shot=16` presente nel JSON è un default per l'esecuzione diretta; gli sbatch lo sovrascrivono con lo sweep `1, 2, 5, 10, 20`.

## 8. Script SLURM

Sono disponibili due job array, uno per ciascuna granularità:

```bash
sbatch scripts/run_steer_block_linear.sbatch
sbatch scripts/run_steer_block_model.sbatch
```

Ogni array contiene 240 job:

```text
2 trasferimenti × 8 dataset × 5 valori few-shot × 3 seed = 240
```

La mappatura è:

- indici `0–119`: `ViT-B-16 → ViT-B-16`;
- indici `120–239`: `ViT-B-16 → ViT-L-14`.

All'interno di ogni trasferimento, l'ordine replica `sbatch_linear.sh`: il seed varia più velocemente, seguito da few-shot e dataset. È possibile lanciare un solo trasferimento con:

```bash
sbatch --array=0-119 scripts/run_steer_block_linear.sbatch
sbatch --array=120-239 scripts/run_steer_block_linear.sbatch

sbatch --array=0-119 scripts/run_steer_block_model.sbatch
sbatch --array=120-239 scripts/run_steer_block_model.sbatch
```

I log applicativi vengono organizzati come:

```text
.log/steer_block_<granularity>_independent/
  <vitb_vitb|vitb_vitl>/
    <dataset>/
      <shots>_shots/
        seed_<seed>_job_<array-job>_<task-id>.log
```

## 9. Validazione

I test sintetici verificano:

- assegnazione completa dei parametri ai blocchi;
- presenza di tutti i block ID attesi;
- conteggio `1`, `13` e `50` sulla sorgente sintetica/ViT;
- cattura delle attivazioni lineari e model;
- raggruppamento di un target con profondità doppia;
- percorso completo `prepare() → steer_correction_context() → forward`;
- compatibilità della granularità residual preesistente.

Risultato sul branch `steer4rebase`:

```text
13 passed
```

È stata inoltre eseguita una validazione strutturale su modelli OpenCLIP reali senza pesi pretrained:

```text
ViT-B-16:  50/50 siti lineari trovati, 152 tensori assegnati, 50/50 attivazioni catturate
ViT-L-14:  98 siti lineari trovati, 296 tensori visuali
```

## 10. Limiti e scelte consapevoli

1. QKV resta packed. La modalità `linear` segue i moduli e i parametri reali di OpenCLIP; non divide artificialmente Q, K e V.
2. Il raggruppamento di profondità differenti è implementato semanticamente per ViT con nomi `transformer.resblocks.N.*`. Per architetture non ViT con numero di siti diverso viene generato un errore esplicito.
3. Il target deve avere profondità almeno pari alla sorgente nella modalità lineare. Il caso inverso non ha una corrispondenza priva di perdita ed è rifiutato.
4. `concat` aumenta la dimensione degli input ridge nel trasferimento B-16 → L-14. `sum_avg` è disponibile come alternativa più economica.
5. La granularità lineare aumenta sensibilmente il costo di estrazione delle feature: 50 JVP locali invece di 13 residual o 1 model.
6. I percorsi dei checkpoint e delle cache nei config sono quelli dell'ambiente HPC corrente e devono esistere sul nodo di calcolo.

## 11. File modificati

L'implementazione principale si trova in:

```text
src/merge_and_rebase/rebase/methods/steer.py
```

I test si trovano in:

```text
tests/test_steer_rebase.py
```

Non è stato eseguito alcun push verso GitHub.

## 12. Corrispondenza fra concetti e implementazione

Questa sezione collega le scelte descritte sopra alle funzioni effettivamente introdotte in `steer.py`.

### 12.1 Enumerazione dei siti lineari

La funzione `_linear_activation_sites(visual)` attraversa `visual.named_modules()` e costruisce una sequenza ordinata di descrittori `_LinearActivationSite`. Ogni descrittore contiene:

- `name`: nome logico stabile del sito;
- `module_name`: nome del modulo PyTorch sul quale registrare l'hook;
- `hook`: tipo di acquisizione, cioè `pre`, `post` oppure `final`.

La scansione riconosce:

- ogni `nn.Conv2d`;
- ogni `nn.Linear`;
- ogni `nn.MultiheadAttention`;
- la matrice top-level `visual.proj`, che in OpenCLIP è un parametro e non un `nn.Linear`.

Per `nn.MultiheadAttention` vengono generati due descrittori logici. Il primo rappresenta `in_proj` e usa un pre-hook sul modulo attention; il secondo rappresenta `out_proj` e usa un post-hook sullo stesso modulo. Il figlio `out_proj` viene escluso dalla normale scansione degli `nn.Linear` per evitare un doppio conteggio e perché il suo hook non verrebbe chiamato dal forward funzionale di PyTorch.

L'ordine restituito dalla funzione è l'ordine causale del forward:

```text
conv1,
layer 0: QKV → attention output → c_fc → c_proj,
layer 1: QKV → attention output → c_fc → c_proj,
...,
proiezione finale
```

Questo ordine è anche quello usato dal carry residuo di `smoothed_residual`.

### 12.2 Assegnazione dei parametri

La funzione `_linear_parameter_blocks(visual)` associa ogni nome prodotto da `visual.named_parameters()` a un ID di blocco.

L'assegnazione diretta copre:

- peso e bias di convoluzioni e lineari;
- `in_proj_weight`, `in_proj_bias`, `bias_k` e `bias_v` della multi-head attention;
- peso e bias di `out_proj`;
- la matrice finale `proj`.

Per i parametri senza un operatore lineare proprio viene applicata una regola semantica:

```text
class_embedding, positional_embedding, ln_pre → conv1
ln_1 del residual block i                  → QKV del block i
ln_2 del residual block i                  → c_fc del block i
ln_post                                    → proj finale
```

Come controllo interno, l'insieme degli ID effettivamente usati deve coincidere con `0, ..., num_sites-1`. Se un sito rimane privo di parametri, la costruzione fallisce con un errore esplicito invece di produrre silenziosamente un blocco nullo.

### 12.3 Selezione della granularità

La funzione `_parameter_blocks_for_visual(visual, block_granularity)` centralizza la scelta:

```text
model    → assegna 0 a tutti i parametri, num_blocks = 1
linear   → usa _linear_parameter_blocks
residual → usa la partizione storica ViT/ResNet
```

Il parametro viene validato in `SteerRebase.prepare()`. Valori diversi da `model`, `linear` e `residual` generano un `ValueError` con l'elenco delle opzioni ammesse.

### 12.4 Acquisizione delle attivazioni

`_activation_capture_for_visual()` crea uno dei seguenti context manager:

- `_NoopActivationCapture` per `model`;
- `_LinearActivationCapture` per `linear`;
- `_BlockActivationCapture` per `residual`.

`_complete_captured_activations()` aggiunge le feature che non provengono da hook, come l'output finale, e verifica che tutti gli ID attesi siano presenti. Un hook non eseguito non viene quindi trasformato in un errore numerico tardivo: il forward termina immediatamente con l'elenco dei blocchi mancanti.

### 12.5 Raggruppamento cross-architecture

`_linear_site_groups(source_visual, target_visual)` analizza nomi nella forma:

```text
transformer.resblocks.<layer>.<ruolo>
```

La parte `<ruolo>` deve coincidere esattamente. Le frontiere dei gruppi di profondità sono calcolate come:

```text
boundary[i] = round(i × target_depth / source_depth)
```

Per il caso 12→24 si ottengono gruppi uniformi di due layer. La formula supporta anche rapporti non interi distribuendo i layer target nel modo più uniforme possibile, purché il target non sia meno profondo della sorgente. Stem e output vengono associati per nome esatto e non entrano nel raggruppamento per profondità.

`_group_linear_site_activations()` applica poi `concat` o `sum_avg` esclusivamente ai membri già selezionati per ruolo.

## 13. Inventario completo dei 50 blocchi sorgente

La tabella seguente esplicita tutti gli ID usati da `ViT-B-16` nella granularità `linear`.

| ID | Transformer layer | Ruolo | Target B-16 | Target L-14 |
|---:|---:|---|---|---|
| 0 | stem | `conv1` + embedding + `ln_pre` | `conv1` | `conv1` |
| 1–4 | 0 | QKV, out, `c_fc`, `c_proj` | layer 0 | layer 0 + 1, per ruolo |
| 5–8 | 1 | QKV, out, `c_fc`, `c_proj` | layer 1 | layer 2 + 3, per ruolo |
| 9–12 | 2 | QKV, out, `c_fc`, `c_proj` | layer 2 | layer 4 + 5, per ruolo |
| 13–16 | 3 | QKV, out, `c_fc`, `c_proj` | layer 3 | layer 6 + 7, per ruolo |
| 17–20 | 4 | QKV, out, `c_fc`, `c_proj` | layer 4 | layer 8 + 9, per ruolo |
| 21–24 | 5 | QKV, out, `c_fc`, `c_proj` | layer 5 | layer 10 + 11, per ruolo |
| 25–28 | 6 | QKV, out, `c_fc`, `c_proj` | layer 6 | layer 12 + 13, per ruolo |
| 29–32 | 7 | QKV, out, `c_fc`, `c_proj` | layer 7 | layer 14 + 15, per ruolo |
| 33–36 | 8 | QKV, out, `c_fc`, `c_proj` | layer 8 | layer 16 + 17, per ruolo |
| 37–40 | 9 | QKV, out, `c_fc`, `c_proj` | layer 9 | layer 18 + 19, per ruolo |
| 41–44 | 10 | QKV, out, `c_fc`, `c_proj` | layer 10 | layer 20 + 21, per ruolo |
| 45–48 | 11 | QKV, out, `c_fc`, `c_proj` | layer 11 | layer 22 + 23, per ruolo |
| 49 | output | `ln_post` + `proj` | output finale | output finale |

All'interno di ogni intervallo di quattro ID l'ordine è sempre:

```text
base + 0 = attention.in_proj (QKV packed)
base + 1 = attention.out_proj
base + 2 = mlp.c_fc
base + 3 = mlp.c_proj
```

Esempio per il transformer layer 7, il cui `base` è 29:

```text
29 = transformer.resblocks.7.attn.in_proj
30 = transformer.resblocks.7.attn.out_proj
31 = transformer.resblocks.7.mlp.c_fc
32 = transformer.resblocks.7.mlp.c_proj
```

## 14. Forme dei tensori durante il fitting

Indichiamo con:

- `N` il numero totale di esempi nello split;
- `M` il numero di esempi selezionati nel support set;
- `C` il numero di classi;
- `D_A=512` la dimensione finale della sorgente B-16;
- `D_B=512` per target B-16 oppure `D_B=768` per target L-14;
- `K=50` per granularità lineare oppure `K=1` per model.

I tensori comuni hanno forma:

| Tensore | Forma |
|---|---|
| `features_A` | `[N, D_A]` |
| `delta_A` | `[N, D_A]` |
| `delta_A_blocks` | `[N, K, D_A]` |
| `features_B` | `[N, D_B]` |
| `W_A` | `[C, D_A]` |
| `W_B` | `[C, D_B]` |
| `selected` | `[M]` |
| `logit_map` | `[C, D_A]` |
| `block_targets` | `[M, K, D_B]` |

Per ogni blocco `k`, Stage 2 riceve:

```text
X_k: [M, H_k]
T_k: [M, D_B]
C_k: [H_k, D_B]
```

dove `H_k` dipende dall'attivazione target. La predizione locale è:

```text
P_k = X_k C_k       con forma [M, D_B]
```

e tutte le predizioni possono essere sommate perché condividono la stessa dimensione finale `D_B`, anche se i rispettivi `H_k` sono diversi.

### 14.1 Esempio B-16 → B-16, granularità lineare

Con 16 shot e `C` classi, `M=16C`. Per un blocco QKV:

```text
delta locale sorgente: [M, 512]
target Stage 1:         [M, 512]
attivazione B-16:       [M, 768]
coefficiente ridge:     [768, 512]
predizione:             [M, 512]
```

Per `c_fc`, l'unica differenza è `H_k=3072`. Per l'output finale, `H_k=512`.

### 14.2 Esempio B-16 → L-14, granularità lineare con concat

Per un gruppo QKV vengono concatenate due attivazioni L-14:

```text
target layer 2i QKV:      [M, 1024]
target layer 2i+1 QKV:    [M, 1024]
input ridge concatenato:  [M, 2048]
target Stage 1:           [M, 768]
coefficiente ridge:       [2048, 768]
```

Per `c_fc`:

```text
[M, 4096] + [M, 4096] → [M, 8192]
coefficiente ridge:       [8192, 768]
```

Questi coefficienti sono i principali responsabili dell'aumento di memoria della variante cross-architecture con `concat`.

### 14.3 Esempio granularità model

Non esiste l'asse `K` dal punto di vista logico, perché vale sempre 1:

```text
delta_A_blocks = delta_A[:, None, :]
```

Per B-16 → L-14:

```text
feature finale target: [M, 768]
target Stage 1:        [M, 768]
coefficiente ridge:    [768, 768]
```

## 15. Pseudocodice della decomposizione JVP

La decomposizione della sorgente può essere riassunta così:

```text
theta0 = parametri pretrained della sorgente
theta1 = parametri fine-tuned della sorgente

f0 = normalize(source(theta0, x))
full = linearized_forward(theta1, x)
delta_full = full - f0

for k in 0 ... K-1:
    theta_k = {}
    for parametro p:
        if block_id[p] == k:
            theta_k[p] = theta1[p]
        else:
            theta_k[p] = theta0[p]

    block_output = linearized_forward(theta_k, x)
    delta_blocks[:, k, :] = block_output - f0

assert approximately_equal(sum(delta_blocks, axis=1), delta_full)
```

L'ultima verifica sfrutta la linearità della JVP. Il codice usa tolleranze numeriche perché floating point, normalizzazione e backend possono introdurre piccoli errori. Una discrepanza viene segnalata con un warning contenente il massimo errore assoluto.

Per `model`, tutti i parametri hanno `block_id=0`, quindi la singola JVP locale coincide con `delta_full`. Per `linear`, solo i parametri associati al sito `k` vengono sostituiti con quelli fine-tuned.

## 16. Pseudocodice del fitting e dell'inferenza

```text
# PREPARE / TRAIN-SIDE
selected = sample_support_set(labels, shots, seed)
logit_map = fit_stage1(features_A, delta_A, head_A,
                       features_B, head_B, selected)

for k in 0 ... K-1:
    target_k = transform_to_B_space(delta_A_blocks[selected, k],
                                    logit_map, pinv(head_B))

    if smoothed_residual:
        fitted_target_k = target_k + rho * carry
    else:
        fitted_target_k = target_k

    coefficient_k = ridge(B_activation_k[selected], fitted_target_k)

    if smoothed_residual:
        prediction_k = B_activation_k[selected] @ coefficient_k
        carry = rho * carry + target_k - prediction_k

# EVAL-SIDE
correction = 0
for k in 0 ... K-1:
    correction += live_B_activation_k @ coefficient_k

return normalize(B_output) + alpha * correction
```

I coefficienti vengono fittati una volta in `prepare()` e riutilizzati in tutti i forward di validazione/test e durante la ricerca di `alpha`.

## 17. Effetto delle scelte sperimentali

Le tre granularità rispondono a ipotesi diverse.

### 17.1 `model`: ipotesi globale

Assume che l'intero effetto del fine-tuning possa essere previsto dalla sola feature finale del target. Non conserva informazione su dove il cambiamento sia nato nella sorgente. È il controllo più compatto e meno costoso.

Un buon risultato di `model` indicherebbe che la struttura interna dei blocchi non è essenziale per il trasferimento, almeno sul task e sul budget few-shot considerati.

### 17.2 `residual`: ipotesi per transformer layer

Assume che sia utile conservare la provenienza per residual block, senza distinguere attention e MLP. È il compromesso storico fra località e costo.

### 17.3 `linear`: ipotesi per operatore

Conserva separatamente attention input projection, attention output e le due proiezioni MLP. Permette alle ridge di sfruttare feature con statistiche e dimensioni differenti.

Un miglioramento rispetto a `residual` suggerirebbe che aggregare attention e MLP nello stesso blocco elimina informazione utile. Un peggioramento può invece indicare:

- support set insufficiente per stimare 50 regressioni;
- dimensionalità troppo elevata, soprattutto con `concat`;
- propagazione del residuo troppo sensibile all'ordine fine dei blocchi;
- maggiore rumore nella decomposizione JVP locale.

## 18. Confronto operativo finale

| Proprietà | `model` | `residual` | `linear` |
|---|---:|---:|---:|
| Blocchi sorgente B-16 | 1 | 13 | 50 |
| JVP locali per batch | 1 | 13 | 50 |
| Ridge B-16→B-16 | 1 | 13 | 50 |
| Siti target grezzi B-16→L-14 | 1 | 25 | 98 |
| Ridge finali B-16→L-14 | 1 | 13 | 50 |
| Hook intermedi | nessuno | residual block | operatori lineari |
| Località preservata | nessuna | transformer layer | singolo operatore |
| Costo relativo | minimo | intermedio | massimo |
| Rischio overfitting few-shot | minimo | intermedio | massimo |

Per un confronto corretto tra le granularità devono restare invariati:

- checkpoint fine-tuned della sorgente;
- source/target pretrained;
- split e seed;
- numero di shot;
- `stage1_lambda` e `ridge_lambda`;
- modalità `independent` o `smoothed_residual`;
- griglia e criterio di selezione di `alpha`.

Le cache devono invece rimanere separate, come già garantito dai config forniti.

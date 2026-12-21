# Report tecnico sulle granularità vision di Steer

Data: 24 settembre 2026

Branch analizzato: `steer4rebase`

Implementazione principale: `src/merge_and_rebase/rebase/methods/steer.py`

La semantica pre-`W_O` di `attention` riprende il percorso text/T5 documentato
nel branch
[`diagnose-block-ridge-t5enc`](https://github.com/FabioBozzoli/merge-and-rebase/tree/diagnose-block-ridge-t5enc),
adattandolo alle classi attention e alla struttura dei ViT OpenCLIP.

## 1. Obiettivo e sintesi

Questo documento descrive le tre modalità di granularità usate dagli esperimenti
vision di Steer:

- `attention`: un target JVP per transformer block, predetto usando per ogni
  blocco target il risultato della self-attention immediatamente prima della
  proiezione di uscita `out_proj`, o `W_O`;
- `linear`: un target JVP e un sito di attivazione per ogni operazione lineare
  rilevante dell'encoder visuale;
- `model`: un solo target JVP per l'intero encoder e una sola feature target,
  cioè la feature visuale finale normalizzata.

La differenza non riguarda soltanto il punto in cui si installano gli hook.
La granularità determina contemporaneamente:

1. come i parametri del source sono partizionati per calcolare i JVP;
2. quanti target di regressione Stage 2 vengono prodotti;
3. quali attivazioni del target sono usate come regressori;
4. quanti ridge separati vengono addestrati;
5. come i layer di architetture con profondità diversa vengono raggruppati.

Riassunto per un source con `L_A` transformer block e un target con `L_B`
transformer block:

| Granularità | Blocchi JVP source | Siti grezzi target | Ridge finali |
|---|---:|---:|---:|
| `attention` | `L_A + 1` | `L_B + 1` | `L_A + 1` |
| `linear` | `4 L_A + 2` | `4 L_B + 2` | `4 L_A + 2` |
| `model` | `1` | `1` | `1` |

Il `+1` di `attention` è il blocco finale `ln_post + proj`. I due siti extra di
`linear` sono lo stem `conv1` e la proiezione visuale finale `proj`.

Per i modelli usati dagli sbatch:

| Trasferimento | `attention`: source/target | `linear`: source/target | `model` |
|---|---:|---:|---:|
| ViT-B/16 → ViT-B/16 | 13 / 13 | 50 / 50 | 1 / 1 |
| ViT-B/16 → ViT-L/14 | 13 / 25, poi 13 gruppi | 50 / 98, poi 50 gruppi | 1 / 1 |

I conteggi `50` e `98` sono stati verificati direttamente sui modelli OpenCLIP
costruiti dall'ambiente del progetto.

## 2. Distinzione tra strategia Stage 2 e granularità

`stage_2_strategy` e `block_granularity` sono due concetti distinti.

- `stage_2_strategy="global_ridge"` seleziona direttamente una ridge globale;
- `stage_2_strategy="block_ridge"` abilita la decomposizione in blocchi;
- `block_granularity` stabilisce la definizione dei blocchi quando si usa il
  percorso block-ridge.

Le configurazioni `attention`, `linear` e `model` descritte qui usano:

```json
{
  "feature_regime": "linear",
  "stage_2_strategy": "block_ridge",
  "block_granularity": "attention | linear | model"
}
```

Il regime `linear` è necessario perché i target per blocco sono ottenuti con
JVP, cioè con la linearizzazione del cambiamento del source rispetto al modello
pretrained.

Avvertenza operativa: nella parte vision il parametro `block_granularity` è
accettato anche quando `stage_2_strategy` non è `block_ridge`, ma in quel caso
la funzione di correzione globale non usa le attivazioni per blocco. Per poter
dire che un esperimento sta realmente usando `attention` o `linear` come
predittori, bisogna quindi verificare entrambe le condizioni:

```text
stage_2_strategy = block_ridge
block_granularity = attention oppure linear
```

Lo sbatch `run_steer_block_attention.sbatch` soddisfa entrambe.

### 2.1 Perché `model` è equivalente a `global_ridge`

Con `block_granularity="model"`:

- tutti i parametri source appartengono al blocco `0`;
- il JVP del blocco `0` coincide con il JVP dell'intero modello;
- l'unica feature target è `f_B`, la feature visuale finale normalizzata;
- viene addestrata una sola ridge.

Pertanto, se anche `global_ridge` usa `feature_regime="linear"`, gli stessi
esempi, la stessa regolarizzazione e la stessa testa, la regressione risolta è
la stessa:

```text
model/block_ridge: X = f_B, Y = target lineare totale, un solo coefficiente
global_ridge:      X = f_B, Y = target lineare totale, un solo coefficiente
```

I due percorsi non sono però letteralmente lo stesso ramo di codice:

- `global_ridge` chiama direttamente `_ridge`;
- `model` passa da `_fit_block_ridge` con un solo blocco;
- `global_ridge` può anche usare il regime `standard`, in cui il delta è la
  differenza non lineare tra feature finetuned e pretrained;
- `model` negli esperimenti descritti usa il regime `linear`, quindi il delta è
  il JVP/tangent delta;
- `model` crea anche la struttura di cache per i blocchi, pur avendone uno solo.

Quindi l'equivalenza è esatta rispetto al problema ridge nel caso lineare, ma
non va generalizzata a una `global_ridge` eseguita con feature non lineari.

## 3. Pipeline comune

### 3.1 Modelli coinvolti

La preparazione usa tre encoder visuali:

- `A_ft`: source finetuned sul task;
- `A_0`: lo stesso source pretrained;
- `B`: target pretrained sul quale applicare la correzione.

Per ogni immagine si calcolano:

- `f_A`, feature normalizzata di `A_0`;
- `delta_A`, variazione linearizzata indotta dai parametri di `A_ft`;
- `f_B`, feature normalizzata di `B`;
- le componenti `delta_A_blocks`;
- le feature intermedie `features_B_blocks`.

I loader source e target vengono ricostruiti con `shuffle=False`, in modo che
la riga `i` delle feature source e la riga `i` delle feature target
corrispondano alla stessa immagine.

### 3.2 Linearizzazione e decomposizione source

Sia `theta_0` il vettore dei parametri pretrained e `Delta theta` il task
vector finetuned. Il delta totale viene approssimato tramite JVP:

```text
delta_A(x) ≈ J_A(x; theta_0) Delta theta
```

La granularità assegna ogni parametro a un blocco `k`. Per ogni blocco viene
costruito un insieme di parametri in cui soltanto il blocco `k` usa il valore
finetuned; tutti gli altri restano al valore pretrained. Si ottiene:

```text
delta_A^(k)(x) ≈ J_A(x; theta_0) Delta theta_k
delta_A(x) ≈ somma_k delta_A^(k)(x)
```

Il codice controlla numericamente la ricostruzione della somma. Se la somma
dei delta per blocco non è vicina al delta lineare totale, emette un warning
con l'errore massimo ma conserva i valori calcolati.

### 3.3 Stage 1

Stage 1 trasforma i delta source in target espressi nello spazio delle feature
di `B`. Per ogni blocco source `k` viene prodotto un target con dimensione pari
alla dimensione dell'embedding finale di `B`:

```text
T_k = delta_A^(k) @ logit_map.T @ pinv(W_B).T
```

dove `W_B` è la zero-shot classification head del target. La granularità cambia
il numero dei tensori `T_k`, non la loro dimensione finale.

La regolarizzazione Stage 1 è selezionata da
`stage1_regularization_mode`:

- `"transported"` (default, comportamento storico) penalizza
  `lambda * ||R D_A||_F^2` e applica lo shrinkage `1 / (1 + lambda)` alla
  soluzione ottenuta con pseudoinversa troncata;
- `"standard"` penalizza `lambda * ||R||_F^2` e risolve la ridge matriciale
  in forma chiusa, scegliendo automaticamente il sistema primale o duale più
  piccolo.

Per studiare la seconda formulazione si usa, per esempio:

```json
{
  "stage1_regularization_mode": "standard",
  "stage1_lambda": 1.0
}
```

### 3.4 Stage 2 block ridge

Per ogni blocco source viene appresa una matrice `C_k`:

```text
C_k = ridge(X_k, T_k)
```

La correzione totale è la somma dei contributi:

```text
correction(x) = somma_k X_k(x) C_k
```

`X_k` dipende dalla granularità:

- pre-`out_proj` attention feature per `attention`;
- output del sito lineare corrispondente per `linear`;
- feature finale `f_B` per `model`.

Con `block_ridge_mode="independent"`, ogni ridge vede direttamente `T_k`.
Con `block_ridge_mode="smoothed_residual"`, il target locale incorpora uno
stato residuo proveniente dai blocchi precedenti, pesato da `rho`. Il numero e
l'ordine dei blocchi diventano quindi rilevanti anche per il carry residuo.

### 3.5 Scaling trace-relative e sweep di lambda Stage 2

`block_ridge_lambda_scaling` controlla l'interpretazione di `ridge_lambda`:

- `"none"` conserva il comportamento storico e usa lo stesso lambda assoluto
  per ogni blocco;
- `"trace"` interpreta `ridge_lambda` come il coefficiente adimensionale
  `beta` e calcola una penalità diversa per ogni blocco:

```text
lambda_b = beta × tr(X_b X_b^T) / n
         = beta × ||X_b||_F² / n
```

Lo scaling rende confrontabile lo shrinkage effettivo di blocchi le cui
attivazioni hanno scale diverse. La modalità si abilita con:

```json
{
  "block_ridge_lambda_scaling": "trace",
  "ridge_lambda": 0.1
}
```

In questa configurazione `0.1` è `beta`, non il lambda assoluto applicato a
ogni matrice. Lo sweep usato dal branch di riferimento varia `beta` sulla
griglia:

```text
1, 0.1, 0.01, 1e-3, 1e-4, 1e-5, 1e-6
```

Il fit usa esclusivamente le righe del support set per calcolare sia la ridge
sia `tr(X_b X_b^T)/n`; non usa il test set per determinare la scala.

### 3.6 Pooling delle attivazioni

La funzione comune `_pool_block_output` applica:

- tensore 3D `[batch, token, hidden]`: media sulla dimensione dei token;
- tensore 4D `[batch, channel, height, width]`: global average pooling spaziale;
- tensore 2D: nessun pooling aggiuntivo.

Nei ViT OpenCLIP correnti l'attention usa `batch_first=True`, quindi il mean
pooling 3D restituisce `[batch, hidden]`.

Le feature intermedie non sono L2-normalizzate dopo il pooling. La feature
globale finale, invece, è sempre L2-normalizzata prima del fit e prima
dell'applicazione live della correzione.

## 4. Granularità `attention`

### 4.1 Significato matematico del punto di cattura

In una self-attention multi-head, dopo softmax e combinazione dei value si ha,
schematicamente:

```text
H_i = AttentionHeads_i(X)
Y_i = H_i W_O + b_O
```

La granularità `attention` cattura `H_i`, non `Y_i`.

Quindi la feature contiene il risultato concatenato/miscelato delle teste dopo
la pesatura dei value, ma prima della proiezione di uscita `W_O`. Non contiene:

- l'effetto di `out_proj`;
- l'aggiunta della residual connection del transformer block;
- l'uscita dell'MLP del block;
- la seconda residual connection.

Questo è diverso dalla vecchia granularità `residual`, che installa un
post-hook sul transformer block completo e osserva la residual stream dopo
attention, MLP e connessioni residue.

### 4.2 Dove vengono installati gli hook

Per ogni `visual.transformer.resblocks.i` viene risolto:

```text
visual.transformer.resblocks.i.attn.out_proj
```

Se l'attention chiama realmente il modulo figlio `out_proj`, viene registrato
un `forward_pre_hook` sul modulo `out_proj`. Il primo input dell'hook è
esattamente `H_i`, cioè il tensore prima di `W_O`.

La sequenza è:

```text
Q,K,V → attention weights → weighted values → [HOOK] → out_proj/W_O
```

Il tensore 3D catturato viene mean-poolato sui token e detached:

```text
X_i = mean_tokens(H_i)
```

### 4.3 Caso speciale `nn.MultiheadAttention`

Nelle versioni/modelli OpenCLIP che usano `nn.MultiheadAttention`, PyTorch non
invoca realmente `module.out_proj.forward`. Passa invece
`out_proj.weight` e `out_proj.bias` a una funzione interna. Di conseguenza un
normale pre-hook sul figlio `out_proj` non scatterebbe.

L'implementazione usa quindi un percorso dedicato:

1. salva il vero `out_proj`;
2. esegue temporaneamente la `MultiheadAttention` con una proiezione identità;
3. l'output restituito dalla MHA diventa il tensore pre-`W_O`;
4. salva e mean-poola quel tensore;
5. applica manualmente il vero `F.linear(H_i, W_O, b_O)`;
6. restituisce al transformer il risultato proiettato originale;
7. ripristina il modulo e il suo `forward` all'uscita dal context manager.

Questo accorgimento rende visibile la feature pre-proiezione senza cambiare il
valore che il resto del modello riceve. I test controllano esplicitamente che
l'output con cattura attiva coincida con l'output baseline.

### 4.4 Definizione dei blocchi source

`attention` cambia le feature predittive di `B`, ma conserva la partizione JVP
transformer-level sul source:

```text
blocco 0: stem + parametri del transformer block 0
blocco 1: parametri del transformer block 1
...
blocco L_A-1: parametri del transformer block L_A-1
blocco L_A: ln_post + proiezione visuale finale proj
```

Lo stem comprende:

- `class_embedding`;
- `positional_embedding`;
- `conv1.weight`;
- `ln_pre.weight` e `ln_pre.bias`.

Questa scelta comporta una lieve asimmetria intenzionale nel blocco `0`: il
target Stage 1 del blocco `0` include sia lo stem sia il primo transformer
block, mentre il suo regressore target è la feature pre-`W_O` della prima
self-attention.

Il blocco finale usa come regressore la feature globale normalizzata e come
target il contributo JVP di `ln_post + proj`.

### 4.5 Numero dei blocchi

Per un ViT con `L` transformer block:

```text
blocchi source = L + 1
siti target grezzi = L + 1
```

Esempi:

- ViT-B/16: 12 attention feature + 1 feature finale = 13;
- ViT-L/14: 24 attention feature + 1 feature finale = 25.

### 4.6 Trasferimento ViT-B/16 → ViT-L/14

Il source produce 12 target transformer-level più il target finale. Il target
espone 24 attention feature più la feature finale. Le 24 feature attention
vengono divise in 12 gruppi consecutivi:

```text
source block 0 ← target attention layer 0 e 1
source block 1 ← target attention layer 2 e 3
...
source block 11 ← target attention layer 22 e 23
source output block 12 ← target feature finale
```

Con `block_group_strategy="concat"` le due feature da 1024 dimensioni vengono
concatenate. Ogni ridge transformer-level riceve quindi un input da 2048
dimensioni. La feature finale ViT-L/14, di dimensione 768, rimane isolata e non
viene mai concatenata alle feature attention.

Con `sum_avg`, le due feature vengono mediate e l'input resta di dimensione
1024. L'implementazione corrente media le feature prima di una singola ridge;
non addestra una ridge separata per ogni membro per poi mediare le predizioni.

### 4.7 Limitazioni

`attention` è supportata solo per visual encoder ViT. Una CLIP ModifiedResNet
non possiede una self-attention per ciascun transformer block e viene quindi
rifiutata con un errore esplicito.

## 5. Granularità `linear`

### 5.1 Obiettivo

`linear` è la granularità più fine. Invece di assegnare un unico target JVP a
un intero transformer block, separa le principali trasformazioni lineari:

```text
stem conv1

per ogni transformer block i:
  attention.in_proj  (QKV packed)
  attention.out_proj (W_O)
  mlp.c_fc            (espansione MLP)
  mlp.c_proj          (proiezione MLP)

proiezione visuale finale proj
```

### 5.2 Siti e hook

| Sito logico | Modulo osservato | Tipo di hook | Feature catturata |
|---|---|---|---|
| `conv1` | `visual.conv1` | post-hook | output convoluzionale dopo `conv1`, con GAP spaziale |
| `attn.in_proj` | modulo `nn.MultiheadAttention` | pre-hook | input dell'attention, prima della proiezione packed QKV |
| `attn.out_proj` | modulo `nn.MultiheadAttention` | post-hook | output dell'attention dopo `W_O` |
| `mlp.c_fc` | modulo `nn.Linear` | post-hook | output di `c_fc`, prima dell'attivazione GELU |
| `mlp.c_proj` | modulo `nn.Linear` | post-hook | output di `c_proj` |
| `proj` | nessun hook | valore finale | feature visuale finale L2-normalizzata |

#### Differenza importante tra `attention` e il sito lineare `out_proj`

Le due modalità non catturano lo stesso tensore:

```text
attention granularity: input di W_O, prima di out_proj
linear / out_proj site: output di W_O, dopo out_proj
```

Nel percorso `linear`, `out_proj` rappresenta una trasformazione lineare
completata, coerentemente con gli altri post-hook sulle operazioni lineari.
Nel percorso `attention`, invece, il punto pre-`W_O` è deliberatamente usato
come descrittore dell'informazione prodotta dalle teste di attenzione.

#### Perché `in_proj` usa un pre-hook

In `nn.MultiheadAttention`, Q, K e V sono spesso implementati come un unico
parametro packed `in_proj_weight`, non come un modulo `nn.Linear` figlio. Non
esiste quindi un modulo QKV su cui installare un post-hook. Il codice registra
un pre-hook sulla MHA e usa il tensore che entra nella proiezione QKV.

#### Perché `out_proj` usa un post-hook sulla MHA

Per lo stesso comportamento funzionale di PyTorch descritto sopra, un hook sul
figlio `out_proj` non scatterebbe. Nel percorso `linear` il post-hook viene
registrato sul modulo MHA completo: il suo output è già stato trasformato da
`W_O` ed è quindi la feature post-`out_proj` desiderata.

### 5.3 Assegnazione dei parametri source

Ogni weight e bias viene associato al sito lineare corrispondente:

- `in_proj_weight`, `in_proj_bias`, `bias_k`, `bias_v` → blocco `in_proj`;
- `out_proj.weight`, `out_proj.bias` → blocco `out_proj`;
- `c_fc.weight`, `c_fc.bias` → blocco `c_fc`;
- `c_proj.weight`, `c_proj.bias` → blocco `c_proj`;
- `proj` → blocco finale.

I parametri che non costituiscono una trasformazione lineare autonoma vengono
aggregati al sito semanticamente più vicino:

- `ln_1` → primo sito attention del transformer block, cioè `in_proj`;
- `ln_2` → primo sito MLP, cioè `c_fc`;
- embedding, positional embedding e `ln_pre` → stem `conv1`;
- `ln_post` → proiezione finale `proj`.

In questo modo ogni parametro visuale appartiene esattamente a un blocco e la
decomposizione JVP resta esaustiva.

### 5.4 Numerazione e conteggi

Per un ViT con `L` layer, l'ordine dei blocchi è:

```text
0 = conv1

per layer i, base = 1 + 4i:
base + 0 = attn.in_proj
base + 1 = attn.out_proj
base + 2 = mlp.c_fc
base + 3 = mlp.c_proj

ultimo = proj
```

Il totale è:

```text
1 + 4L + 1 = 4L + 2
```

Quindi:

- ViT-B/16, `L=12`: `4×12+2 = 50` blocchi;
- ViT-L/14, `L=24`: `4×24+2 = 98` blocchi.

### 5.5 Grouping cross-architecture

Nel trasferimento ViT-B/16 → ViT-L/14, i siti non vengono raggruppati soltanto
per posizione. Il codice conserva il ruolo dell'operazione:

```text
B layer i / in_proj  ← L layer 2i / in_proj  + L layer 2i+1 / in_proj
B layer i / out_proj ← L layer 2i / out_proj + L layer 2i+1 / out_proj
B layer i / c_fc     ← L layer 2i / c_fc     + L layer 2i+1 / c_fc
B layer i / c_proj   ← L layer 2i / c_proj   + L layer 2i+1 / c_proj
```

Non vengono mai mescolati QKV, attention output, espansione MLP e proiezione
MLP nello stesso gruppo. `conv1` e `proj` restano singleton.

Con `concat`, una coppia di siti hidden-size del ViT-L/14 produce un regressore
da `2×1024 = 2048` dimensioni. Per `c_fc`, la dimensione è maggiore perché
l'MLP è espanso. Con `sum_avg`, i siti omologhi vengono mediati e la dimensione
non raddoppia.

Il grouping usa confini proporzionali arrotondati:

```text
boundary_i = round(i × target_depth / source_depth)
```

Quindi gestisce anche rapporti di profondità non interi, purché il target non
sia meno profondo del source. Un target meno profondo viene rifiutato.

### 5.6 Costo computazionale

`linear` richiede un forward-mode JVP per blocco source e per batch, oltre al
JVP totale. Per ViT-B/16 significa 50 componenti; `attention` ne richiede 13 e
`model` una sola. `linear` è quindi la modalità più costosa sia in tempo sia in
spazio cache.

Ha però il vantaggio di non costringere attention e MLP dello stesso
transformer block a condividere lo stesso target di regressione.

## 6. Granularità `model`

### 6.1 Partizione source

Tutti i parametri dell'encoder visuale ricevono block id `0`:

```text
block_ids = (0, 0, ..., 0)
num_blocks = 1
```

Il singolo delta per blocco coincide quindi con il delta lineare totale del
modello.

### 6.2 Cattura target

Non viene installato alcun hook intermedio. `_NoopActivationCapture` mantiene
un dizionario vuoto e il blocco `0` viene riempito dopo il forward con:

```text
f_B = L2_normalize(target_visual(images))
```

La feature è quella dopo:

- patch embedding;
- tutti i transformer block;
- pooling del token/output visuale;
- `ln_post`;
- proiezione visuale finale `proj`;
- normalizzazione L2 applicata da Steer.

### 6.3 Regressione

Esiste un solo target `T_0`, una sola matrice `C_0` e una sola predizione:

```text
C_0 = ridge(f_B, T_0)
correction = f_B C_0
```

Non avvengono grouping, concatenazioni o somme tra blocchi. I parametri
`block_group_strategy` e l'ordine dei blocchi non hanno effetto pratico.
Anche `smoothed_residual` coincide con `independent`, perché lo stato residuo
iniziale è zero e non esiste un blocco successivo.

### 6.4 Interpretazione

`model` misura quanto del task vector source totale può essere predetto usando
soltanto la rappresentazione globale del target. È la granularità minima e
costituisce la baseline naturale per capire se le feature intermedie di
`attention` o `linear` aggiungono informazione utile.

## 7. Confronto diretto

| Proprietà | `attention` | `linear` | `model` |
|---|---|---|---|
| Scala source | transformer block | singola operazione lineare | intero modello |
| Feature attention | pre-`W_O` | pre-QKV e post-`W_O` come siti distinti | nessuna |
| Feature MLP | nessuna | post-`c_fc`, post-`c_proj` | nessuna |
| Stem target | non osservato separatamente | post-`conv1` | assorbito in `f_B` |
| Output finale | blocco separato | blocco separato | unico blocco |
| Hook per layer | 1 pre-hook speciale | 4 siti per layer | 0 |
| Blocchi ViT-B/16 | 13 | 50 | 1 |
| Blocchi ViT-L/14 | 25 | 98 | 1 |
| Supporto ResNet | no | sì, tramite scansione lineari/conv | sì |
| Costo JVP ViT-B | 13 componenti | 50 componenti | 1 componente |
| Informazione locale | solo attention pre-proiezione | attention + MLP + stem | nessuna |

## 8. Cache

Le cache sono separate per granularità dalla directory del regime:

```text
residual  → linear/
attention → linear_attentiongranularity/
linear    → linear_lineargranularity/
model     → linear_modelgranularity/
```

Ogni split conserva almeno:

```text
features_A.pt
delta_A.pt
features_B.pt
y_A.pt
delta_A_blocks.pt
features_B_blocks.pt
```

`delta_A_blocks.pt` ha forma concettuale:

```text
[numero_esempi, numero_blocchi_source, dimensione_embedding_source]
```

`features_B_blocks.pt` è un dizionario `block_id → Tensor`. Le dimensioni dei
blocchi possono differire: per esempio il blocco finale può avere la dimensione
dell'embedding congiunto CLIP, diversa dalla hidden size del transformer.

La separazione impedisce che una cache `residual`, `linear`, `attention` o
`model` venga interpretata con una topologia di blocchi incompatibile.

Lo sbatch attention usa inoltre una root esplicitamente separata:

```text
/work/intesasanpaolo_phd/merge-and-rebase/features/
  steer_block_attention_independent/<transfer>
```

## 9. Applicazione live durante la valutazione

Durante l'evaluation, `steer_correction_context` sostituisce temporaneamente
`encode_image` con un wrapper.

Per ogni batch:

1. crea il capture context coerente con `block_granularity`;
2. installa gli hook o il wrapper MHA richiesto;
3. esegue il vero `encode_image`;
4. rimuove/ripristina gli hook;
5. L2-normalizza la feature finale;
6. completa il dizionario dei blocchi aggiungendo la feature finale dove
   richiesto;
7. applica gli stessi grouping usati durante il fit;
8. calcola la somma delle ridge;
9. moltiplica la correzione per `alpha`;
10. restituisce `f_B_normalizzata + alpha × correction`.

Fit e inferenza usano quindi gli stessi punti di cattura. Questo è essenziale:
una ridge addestrata sulle feature pre-`W_O` non può essere applicata alle
feature post-`W_O` o alla residual stream senza cambiare il problema appreso.

## 10. Lettura degli esperimenti

### Se `attention` supera `model`

Le feature prodotte dalle teste di attenzione prima di `W_O` contengono
informazione sul task che non è recuperabile altrettanto bene dalla sola
feature globale finale.

### Se `linear` supera `attention`

Separare QKV input, attention output, espansione MLP e proiezione MLP fornisce
informazione utile oltre al solo risultato pre-`W_O`. Il guadagno può provenire
dallo stem, dall'MLP o dalla maggiore localizzazione del target JVP.

### Se `model` è uguale o migliore

La feature finale è già sufficiente oppure la maggiore granularità aumenta la
varianza del fit few-shot. Con pochi esempi, regressori molto larghi come i
concat B→L possono essere più difficili da regolarizzare.

### Confronto corretto

Per attribuire le differenze alla granularità bisogna mantenere uguali:

- dataset e split;
- numero di shot e seed;
- source/target checkpoint;
- `stage1_lambda` e `ridge_lambda`;
- `block_ridge_mode` e `rho`;
- `block_group_strategy`;
- ricerca di `alpha`;
- zero-shot head e prompt templates.

## 11. Mappa del codice

Le funzioni principali sono:

| Responsabilità | Simbolo |
|---|---|
| Enumerazione siti lineari | `_linear_activation_sites` |
| Partizione parametri lineare | `_linear_parameter_blocks` |
| Partizione parametri per granularità | `_parameter_blocks_for_visual` |
| Cattura residual block | `_BlockActivationCapture` |
| Cattura pre-`W_O` | `_AttentionActivationCapture` |
| Cattura siti lineari | `_LinearActivationCapture` |
| Nessuna cattura intermedia | `_NoopActivationCapture` |
| Selezione capture context | `_activation_capture_for_visual` |
| Calcolo JVP e feature cache | `_collect_linear_split` |
| Mapping lineare cross-depth | `_linear_site_groups` |
| Grouping transformer-level | `_group_blocks_concat`, `_group_blocks_sum_avg` |
| Fit ridge per blocco | `_fit_block_ridge` |
| Somma delle predizioni | `_predict_block_ridge` |
| Applicazione live | `steer_correction_context` |

## 12. Configurazioni operative

### Attention

```json
{
  "feature_regime": "linear",
  "stage_2_strategy": "block_ridge",
  "block_granularity": "attention"
}
```

Lo script operativo è:

```bash
sbatch scripts/run_steer_block_attention.sbatch
```

### Linear

```json
{
  "feature_regime": "linear",
  "stage_2_strategy": "block_ridge",
  "block_granularity": "linear"
}
```

### Model

```json
{
  "feature_regime": "linear",
  "stage_2_strategy": "block_ridge",
  "block_granularity": "model"
}
```

### Global ridge diretta

La forma diretta equivalente a `model` nel regime lineare è:

```json
{
  "feature_regime": "linear",
  "stage_2_strategy": "global_ridge"
}
```

Quest'ultima non è una granularità a blocchi: salta direttamente il fit
block-ridge e risolve una ridge globale sulla feature finale.

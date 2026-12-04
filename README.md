# Retrieval testo → video su EPIC-KITCHENS-100 con allineamento contrastivo

Progetto del corso di Deep Learning, **Track 15: Vision-Language Alignment with CLIP for Video**.
Studente: Lorenzo Didomenico.

La relazione completa (motivazioni, esperimenti, risultati e limiti) è in [docs/REPORT.md](docs/REPORT.md).

## In breve

Scrivi una frase, per esempio *"cut the onion"*, e il sistema restituisce le clip di cucina di
EPIC-KITCHENS-100 ordinate dalla più alla meno simile alla frase. Non usa metadati: confronta
direttamente il contenuto del video con il testo.

L'idea è quella di CLIP: video e testo vengono portati nello **stesso spazio vettoriale**, dove una
clip e la frase che la descrive finiscono vicine. Due encoder pre-addestrati e **congelati** estraggono
le feature (una volta sola, salvate su disco); due piccole reti MLP, le uniche parti allenate, le
proiettano nello spazio comune.

```
clip video (8 frame) ─► TimeSformer (congelato) ─► vettore 768 ─► MLP video ─┐
                                                                            ├─► spazio comune (d = 128)
frase                ─► MPNet (congelato)       ─► vettore 768 ─► MLP testo ─┘    similarità coseno
                                                                                  → classifica delle clip
```

- **Encoder video:** TimeSformer pre-addestrato su Kinetics-400 (`facebook/timesformer-base-finetuned-k400`).
- **Encoder testo:** MPNet (`sentence-transformers/all-mpnet-base-v2`); BERT solo come confronto.
- **Teste MLP:** `Linear(768, 1024) → GELU → Dropout → Linear(1024, 128) → normalizzazione L2`, una per modalità.
- **Loss:** InfoNCE simmetrica in versione *multi-positivo*: nel batch, oltre alla coppia giusta, sono
  positive anche le clip con lo stesso verbo e lo stesso nome (es. due "open door" diversi).
- **Metriche:** R@1, R@5, R@10 e rango mediano testo → video sul test set.

## Dove trovare cosa, rispetto alla consegna

| Obiettivo della consegna | Cosa è stato fatto | Dove |
| :--- | :--- | :--- |
| 1. Baseline | Encoder congelati + proiezioni lineari casuali, mai allenate (più un riferimento con regressione ridge) | `src/evaluation/baseline_zero_shot.py`, `src/evaluation/linear_alignment.py` |
| 2. Encoder video e testo | TimeSformer per il video; MPNet e BERT per il testo | `src/models/timesformer.py`, `src/models/text_encoders.py` |
| 3. Allineamento contrastivo | Teste MLP allenate con InfoNCE multi-positivo, iperparametri scelti sul validation | `src/models/heads.py`, `src/training/` |
| 4. Valutazione e zero-shot | R@1/5/10 sul test; zero-shot su combinazioni e nomi mai visti, su sinonimi mai visti e su clip esterne | `src/evaluation/evaluate_test.py`, `src/evaluation/zero_shot_sinonimi.py`, `src/evaluation/demo_clip_esterne.py` |
| Extra: analisi degli errori | Coppie verbo/nome più confuse, R@10 per verbo e per frequenza, tipi di errore, t-SNE | `src/evaluation/error_analysis.py`, `src/evaluation/plot_tsne.py`, `figures/` |
| Extra: fine-tuning | Ultimi 4 layer di MPNet allenabili, con confronto tra miglioramento e costo di calcolo | `src/models/text_finetune.py`, `src/evaluation/finetune_eval.py` |

## Risultati in breve

Valutazione testo → video sul **test set ufficiale delle annotazioni di retrieval** (9.668 clip):
ogni frase è una query, e tutte le 9.668 clip del test sono i candidati da ordinare.
R@K = percentuale di query in cui una clip giusta è tra le prime K; rango mediano = posizione
mediana della prima clip giusta (più basso è meglio).

Si usano due definizioni di "clip giusta" (`src/evaluation/metrics.py`):

- **classe**: è giusta ogni clip con lo **stesso verbo e lo stesso nome** della frase. Per la query
  *"open door"* va bene qualsiasi clip in cui si apre una porta. È la metrica principale.
- **esatto**: è giusta **solo** la clip da cui viene la frase. È molto più severa, perché nel test
  ci sono tante clip quasi identiche (es. 146 "open cupboard" e 93 "turn on tap").

| Modello | classe R@1 | classe R@5 | classe R@10 | classe rango mediano | esatto R@10 | esatto rango mediano |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Caso (valore atteso) | 0.68 | 2.95 | 5.14 | 235 | 0.10 | 4834.5 |
| Baseline: proiezioni casuali (media di 10 seed) | 0.45 | 2.28 | 4.22 | 406.3 | 0.10 | 4773.3 |
| Regressione ridge (riferimento lineare) | 16.67 | 37.59 | 50.16 | 10 | 6.33 | 491 |
| MLP + InfoNCE classica (`diag`, 3 seed) | 32.77 ± 1.26 | 60.40 ± 1.11 | 70.56 ± 0.45 | 3.3 | **15.95** ± 0.26 | **116** |
| **MLP + InfoNCE multi-positivo (`classe`, 3 seed), modello finale** | **37.34** ± 2.10 | **64.86** ± 1.36 | **73.68** ± 0.40 | **2.3** | 14.27 ± 0.27 | 137.8 |

Come leggerla:

- La **baseline** è al livello del caso, come deve essere: due proiezioni casuali e indipendenti non
  allineano niente. Serve da "pavimento".
- La **ridge** dimostra che le feature congelate contengono già informazione utile, ma una mappa
  lineare non basta: le MLP allenate con la loss contrastiva arrivano a 73.7 di R@10 contro 50.2.
- La loss **multi-positivo** (`classe`) migliora la metrica per classe (+3.1 R@10, +4.6 R@1) perché
  smette di trattare come negative le clip con la stessa azione. Il prezzo è un leggero calo sulla
  metrica esatta, che premia proprio il separare clip quasi identiche.

Tutti i numeri sono in `experiments/final/final_test.csv`; i risultati zero-shot (combinazioni e
parole mai viste, clip esterne) sono descritti in [docs/REPORT.md](docs/REPORT.md).

## Installazione

Serve [conda](https://docs.conda.io) (Miniconda basta). L'ambiente è descritto in `environment.yml`:
Python 3.12, PyTorch, PyTorch Lightning, transformers e sentence-transformers (per gli encoder),
wandb (per i log) e `ffmpeg` (per tagliare le clip e leggerne i frame).

```bash
git clone https://github.com/lorenzodidomenic/dl26-project-ek100-clip-video-retrieval.git
cd dl26-project-ek100-clip-video-retrieval

conda env create -f environment.yml
conda activate dl-project
```

Tutti i comandi del README vanno lanciati **dalla cartella principale della repo**
(es. `python src/training/train.py ...`): gli script trovano da soli i percorsi di `data/` ed `experiments/`.

Alcune note:

- **Hardware.** Tutto il progetto è stato eseguito su un Mac, senza GPU. Le teste MLP si allenano su
  CPU (default di `train.py`, opzione `--accelerator` per `mps` o `cuda`); gli encoder usano da soli
  MPS se c'è, altrimenti la CPU. `torch` installato con pip include CUDA su Linux.
- **Modelli pre-addestrati.** TimeSformer, MPNet e BERT vengono scaricati da Hugging Face al primo
  uso e restano nella cache locale: serve la connessione solo la prima volta.
- **wandb.** `train.py`, `grid.py` ed `evaluate_test.py` registrano le run su wandb
  (progetto `dl26-ek100-clip-retrieval`). Per usarlo serve `wandb login`; altrimenti si aggiunge
  `--wandb-mode disabled` (niente wandb) o `--wandb-mode offline` (log solo in locale, in
  `experiments/wandb/`). I risultati ufficiali restano comunque nei CSV su git.
- **Senza conda.** Si può usare un `venv` installando con `pip` i pacchetti elencati sotto `pip:` in
  `environment.yml`, più `ffmpeg` dal sistema (es. `brew install ffmpeg` su Mac).

## Dati

### Da dove vengono

**EPIC-KITCHENS-100**: video in prima persona (egocentrici) girati in cucine reali, con una frase per
ogni azione (es. *"open the fridge"*). Si usano le **annotazioni del Multi-Instance Retrieval
challenge**, che sono già nella repo e non vanno scaricate:

```
src/datasets/epic-kitchens-100-annotations/retrieval_annotations/
├── EPIC_100_retrieval_train.csv   # 67.217 clip, 495 sessioni: inizio/fine, frase, classe di verbo e nome
└── EPIC_100_retrieval_test.csv    #  9.668 clip, 138 sessioni
```

I **video** invece vanno scaricati dal sito ufficiale (data.bris.ac.uk): 633 sessioni, circa
**1.1 TB**. Licenza dei dati: CC BY-NC 4.0, solo uso non commerciale.

### Split

`src/datasets/make_split.py` crea `data/splits/split.csv` (una riga per clip):

| Split | Clip | Come è fatto |
| :--- | :---: | :--- |
| train | 56.430 | il train ufficiale meno il validation |
| val | 10.787 | 78 **sessioni intere** tolte dal train (circa il 15% per partecipante, seed 0) |
| test | 9.668 | il test ufficiale, usato **una sola volta** per la valutazione finale |

Il validation è fatto di sessioni intere, non di clip a caso: clip vicine della stessa sessione si
somigliano molto, e un validation di clip sparse darebbe numeri troppo ottimisti. Le sessioni scelte
sono salvate in `data/splits/split_info.json`, così lo split si può rifare identico.

### Dalle clip alle feature

Gli encoder sono congelati, quindi le feature si estraggono **una volta sola** e il training lavora
solo su vettori, senza mai rileggere i video:

- **video:** ogni clip viene tagliata con ffmpeg, se ne prendono **8 frame equidistanti** e
  TimeSformer ne fa un vettore da 768 (il token CLS) → `data/features/timesformer_k400_8f/timesformer_k400_8f.npz`;
- **testo:** ogni frase diversa viene codificata una volta sola con MPNet (o BERT) → un vettore da 768
  → `data/features/text/mpnet.npz` (e `bert.npz`).

Ogni file `.npz` contiene la matrice `features` (76.885 × 768) e il `narration_id` di ogni riga: video
e testo si accoppiano sempre per `narration_id`, mai per posizione.

### Come rigenerarli

La cartella `data/` non è su git (è troppo grande). Per ricrearla, nell'ordine:

```bash
# 1. video → clip → feature video, un blocco di sessioni alla volta (riprende da dove era se interrotto)
python src/datasets/full_pipeline.py --limit 2 --keep-videos   # prova su 2 sessioni
python src/datasets/full_pipeline.py                           # tutte le 633 sessioni

# 2. split train / val / test
python src/datasets/make_split.py

# 3. feature testo (legge le frasi da split.csv)
python src/datasets/extract_text_features.py --encoder mpnet bert
```

#### Il passo 1 nel dettaglio: scarica → taglia → estrai → cancella

Il problema: i video pesano circa **1.1 TB** e sul disco non ci stanno. Ma al training servono solo
le feature (circa 0.5 GB in tutto). `src/datasets/full_pipeline.py` quindi non scarica tutto e poi
elabora: divide le 633 sessioni in **blocchi da circa 10 GB** (`--batch-gb`) e per ogni sessione del
blocco fa questo ciclo:

```
 1. SCARICA      video della sessione da data.bris.ac.uk (pezzi in parallelo)   parallel_download.py
       │
 2. CONTROLLA    md5 del video: se è sbagliato, lo mette da parte e non va avanti
       │
 3. TAGLIA       una clip mp4 per ogni riga delle annotazioni (inizio/fine)       cut_clips.py (ffmpeg)
       │         e sceglie gli 8 frame equidistanti di ogni clip
       │
 4. ESTRAI       TimeSformer → un vettore da 768 per clip                          extract_features.py
       │         → data/features/timesformer_k400_8f/sessions/<sessione>.npz
       │
 5. CANCELLA     clip e video, ma SOLO se la sessione ha una feature per ogni clip
                 delle annotazioni; altrimenti tiene tutto e la segnala
```

A fine blocco unisce i file delle sessioni in `timesformer_k400_8f.npz`, quello usato dal training.

Altri dettagli utili:

- **Download ed elaborazione si sovrappongono:** mentre un blocco viene tagliato ed estratto, il
  successivo si scarica. Sul disco ci sono al massimo due blocchi di video alla volta, e prima di
  scaricare lo script controlla che ci sia spazio (`--margin-gb`).
- **Si può interrompere e rilanciare:** le sessioni che hanno già tutte le feature vengono saltate, e
  quelle con problemi (download fallito, md5 sbagliato, feature incomplete) vengono elencate alla fine.
  Basta rilanciare lo stesso comando per riprovarle.
- **Tempi:** in tutto ha richiesto **diversi giorni**, tra download e interruzioni. Dal log
  (558 sessioni registrate), su un Mac senza GPU il taglio delle clip con ffmpeg ha preso circa
  **38 ore** e l'estrazione delle feature con TimeSformer circa **17 ore**; il resto è download.
- **Conseguenza:** i video grezzi non ci sono più. Per questo il fine-tuning dell'encoder video
  (obiettivo extra) richiederebbe di riscaricarli; vedi [docs/REPORT.md](docs/REPORT.md).

### Cosa c'è in `data/` alla fine

```
data/
├── features/
│   ├── timesformer_k400_8f/   # feature video: un .npz per sessione + quello unito
│   └── text/                  # mpnet.npz, bert.npz (+ subset4p/, studio pilota)
├── splits/                    # split.csv, split_info.json (+ subset4p/, studio pilota)
└── demo/clips/                # clip esterne della demo (vedi sotto)
```

`subset4p/` è l'archivio dello **studio pilota** fatto all'inizio su 4 soli partecipanti
(P22, P24, P27, P30), prima di avere il dataset completo.

Le **clip della demo** sono video Pexels, non su git: per rifarle si scaricano dai link in
`experiments/demo/clips.csv`, che riporta per ognuna frase, file originale e secondi del taglio.

## Pipeline degli esperimenti

Con le feature in `data/` (sezione precedente), gli esperimenti seguono questo ordine. Ogni passo
legge i risultati del precedente e scrive i suoi in `experiments/` (numeri) e `figures/` (grafici).

| Passo | Domanda a cui risponde | Script principale | Usa il test? |
| :---: | :--- | :--- | :---: |
| 1 | Quanto vale il retrieval senza allenare niente, e con una mappa lineare? | `baseline_zero_shot.py`, `linear_alignment.py` | no (solo alla fine, come riferimento) |
| 2 | Il codice di training è corretto? | `overfit_check.py` | no |
| 3 | Quali iperparametri e quale loss? | `grid.py`, `grid_results.py` | no |
| 4 | Allenare il modello finale | `train.py --config final.yaml` | no |
| 5 | Fissare i modelli prima di vedere il test | `manifest.json` | no |
| 6 | Quanto va bene sul test? | `evaluate_test.py` | **sì, una volta** |
| 7 | Dove sbaglia? Funziona su parole e video mai visti? | `error_analysis.py`, `zero_shot_sinonimi.py`, `demo_clip_esterne.py` | sì, solo lettura |
| 8 | Allenare anche gli ultimi layer di MPNet migliora il retrieval? Quanto costa? | `extract_text_hidden.py`, `train.py --finetune-layers`, `finetune_eval.py` | **sì, una volta** (solo informativo) |

Il **test set non viene mai usato** prima del passo 6: tutte le scelte (iperparametri, loss, epoca
migliore) si fanno sul validation.

### 1. Riferimenti: baseline e ridge

```bash
python src/evaluation/baseline_zero_shot.py                          # obiettivo minimo 1
python src/evaluation/linear_alignment.py                            # ridge sul val, sceglie λ
python src/evaluation/linear_alignment.py --split test --encoder mpnet   # ridge sul test, con il λ del val
```

- **Baseline** (`baseline_zero_shot.py`): video e testo passano per due proiezioni lineari **casuali e
  mai allenate**, poi si misura il retrieval. Ripetuta con 10 seed. È il "pavimento": deve uscire al
  livello del caso.
- **Ridge** (`linear_alignment.py`): una matrice W che porta il testo nello spazio video, calcolata in
  forma chiusa (nessuna epoca). È il riferimento lineare che le MLP devono battere.

Output in `experiments/results/` (`baseline_zero_shot.csv`, `linear_alignment.csv`, `linear_alignment_test.csv`).

### 2. Controllo di correttezza

```bash
python src/training/overfit_check.py
```

Allena le teste su sole 256 coppie del train: devono memorizzarle (loss vicina a 0, R@1 vicino al 100%).
Se non ci riescono c'è un bug, quasi sempre nell'allineamento video–testo o nella loss.

### 3. Scelta degli iperparametri (sul validation)

```bash
python src/training/grid.py --dry-run           # elenca le 48 run della griglia
python src/training/grid.py --group griglia     # le lancia (si può interrompere e rilanciare)
python src/evaluation/grid_results.py           # tabella, effetti principali, heatmap, scelta
```

- La griglia è in `experiments/configs/grid.yaml`: lr × dropout × τ (fissa/appresa) × batch × d = 48 config.
- Le 5 migliori vengono rilanciate con i seed 1 e 2 (`grid.py --seeds 1 2 --only <nomi>`): le prime
  erano separate da meno del rumore tra seed.
- Poi l'**ablation della loss** sulla config scelta (`grid.py --positives classe ...`): InfoNCE classica
  (`diag`), positivi = stessa frase (`frase`), positivi = stesso verbo e nome (`classe`). Vince `classe`.
- Regola di scelta: vince la media più alta sui 3 seed; se due config sono "alla pari" (differenza
  minore di una deviazione standard) vince la più semplice.

Il criterio è sempre **classe R@10 sul validation**. Il risultato è `experiments/configs/final.yaml`;
la storia completa della scelta è in `experiments/final/manifest.json`.
Output: `experiments/results/griglia_*.csv`, `figures/griglia_*.png`.

### 4. Training del modello finale

```bash
python src/training/train.py --config experiments/configs/final.yaml --seed 0
python src/training/train.py --config experiments/configs/final.yaml --seed 1
python src/training/train.py --config experiments/configs/final.yaml --seed 2
python src/evaluation/plot_training.py <nome run>    # curve di una run (loss, R@10, τ)
```

Ogni run usa early stopping sul validation (si ferma dopo 10 epoche senza miglioramento) e salva:
- `experiments/checkpoints/<nome run>.ckpt`: pesi dell'epoca migliore, più media e deviazione standard
  del train usate per normalizzare le feature (servono anche al test);
- `experiments/logs/train_<nome run>.csv`: una riga per epoca.

Il nome della run riassume la config, es. `mpnet_h1024_d128_p0.3_lr0.0001_b256_taufix_posclasse_s0`.

**Cosa cambia con il seed.** Il seed (`--seed`, suffisso `_s0`, `_s1`, `_s2` nel nome) controlla
solo le parti casuali del training (`src/training/train.py`):

| Il seed tocca | Il seed **non** tocca |
| :--- | :--- |
| l'inizializzazione dei pesi delle due MLP (`pl.seed_everything`) | i dati: split, feature e normalizzazione sono gli stessi per ogni seed |
| le maschere del dropout a ogni passo | i batch del validation: permutazione fissa con `VAL_SEED = 0`, uguale per tutte le run |
| l'ordine in cui il train viene mescolato a ogni epoca, quindi quali clip finiscono nello stesso batch e fanno da negativi | le metriche: si calcolano sempre su tutto il validation (o test) |

Per questo ogni modello finale è allenato con **3 seed** e i risultati sono riportati come media ±
deviazione standard: la deviazione standard misura quanto il risultato dipende dal caso, e due
config che differiscono meno di così sono considerate alla pari. Su CPU lo stesso seed ridà lo stesso
risultato; su MPS non è garantito, per questo il default è `--accelerator cpu`.
Su CPU (Mac) le tre run finali hanno richiesto tra 5 e 8 minuti ciascuna (53–82 epoche, da wandb).

### 5. Congelamento dei modelli

Prima di toccare il test, i checkpoint scelti vengono copiati in `experiments/final/` con nomi brevi
(`classe_s0.ckpt`, `diag_s0.ckpt`, ...) e il loro **sha256** viene scritto in
`experiments/final/manifest.json`, insieme al motivo della scelta e alle metriche sul validation.
Così la valutazione può verificare di usare esattamente i modelli scelti prima di vedere il test.
I 6 checkpoint del manifest sono su git (circa 7 MB l'uno): `classe_s0/1/2.ckpt` (modello finale) e
`diag_s0/1/2.ckpt` (InfoNCE classica, per il confronto). Con questi e le feature in `data/` i passi 6
e 7 si rifanno senza riallenare.

### 6. Valutazione sul test (una volta sola)

```bash
python src/evaluation/evaluate_test.py --split val     # verifica: deve ritrovare i numeri del val
python src/evaluation/evaluate_test.py --split test    # la valutazione vera, una volta sola
```

Valuta tutti i modelli con lo stesso codice (caso, baseline, ridge, MLP `diag`, MLP `classe`) e
controlla lo sha256 di ogni checkpoint. Se `experiments/final/final_test.csv` esiste già si ferma:
il test si valuta una volta sola.
Output: `experiments/final/final_test.csv` (la tabella dei risultati) e `final_test_ranks.npz`
(il rango di ogni query per ogni modello, usato dalle figure).

Confronto MPNet contro BERT (fatto dopo, solo informativo):

```bash
python src/evaluation/evaluate_test.py --encoder bert --split test
python src/evaluation/encoder_compare.py        # → experiments/results/encoder_compare.csv
```

### 7. Figure, analisi degli errori e zero-shot

Nessuno di questi script fa scelte: leggono i risultati del passo 6 o ricalcolano le similarità dai
checkpoint congelati.

| Comando | Cosa produce |
| :--- | :--- |
| `python src/evaluation/final_figures.py` | `figures/test_*.png`: curva R@K, tabella finale a barre, combinazioni nuove, matrice frasi × video |
| `python src/evaluation/plot_tsne.py` | `figures/tsne_*_test.png`: t-SNE dello spazio appreso, delle combinazioni nuove e al variare della perplexity |
| `python src/evaluation/error_analysis.py` | `figures/analisi_*.png`: R@10 per verbo e per frequenza nel train, tipi di errore del top-1, coppie verbo/nome più confuse |
| `python src/evaluation/zero_shot_sinonimi.py` | frasi del test con un sinonimo mai visto nel train (es. *pan → skillet*): `experiments/final/zero_shot_sinonimi.csv`, `figures/zero_shot_sinonimi.png` |
| `python src/evaluation/demo_clip_esterne.py` | il modello su 6 clip esterne (Pexels): `figures/demo_clip_esterne.png` |
| `python src/evaluation/demo_clip_esterne.py --query "slice watermelon"` | una frase qualsiasi contro le clip della demo, risultato a schermo |

Le note `.md` in `figures/` spiegano come leggere le figure meno immediate.

### 8. Extra: fine-tuning parziale di MPNet

Finora l'encoder di testo era congelato. Qui si lasciano allenare anche i suoi **ultimi 4 layer** (su 12),
con learning rate 1e-5 (le teste restano a 1e-4), per vedere se il retrieval migliora e quanto costa in più.
Si fa solo per il testo: per il video servirebbero i video grezzi, che sono stati cancellati dopo
l'estrazione delle feature.

Il trucco per farlo su CPU: i primi 8 layer restano congelati, quindi per una stessa frase danno sempre lo
stesso risultato. Si calcola **una volta sola** l'output del layer 8 per ogni frase e lo si salva; a ogni
passo di training girano solo gli ultimi 4 layer.

```bash
python src/datasets/extract_text_hidden.py --layers 4          # cache: data/features/text/mpnet_hidden_L8.npz
python src/training/overfit_check.py --finetune-layers 4        # controllo di correttezza anche con i 4 layer
python src/training/train.py --config experiments/configs/finetune.yaml --seed 0   # poi 1 e 2
python src/evaluation/finetune_eval.py                          # test, una volta sola
```

- `extract_text_hidden.py` controlla da solo che, partendo dalla cache, gli ultimi 4 layer ridiano le feature
  congelate `mpnet.npz` (differenza massima circa 5e-7).
- `finetune.yaml` è `final.yaml` più `finetune_layers: 4` e `lr_text`. Senza `--finetune-layers` (default 0)
  `train.py` si comporta come prima. Il nome della run ha il suffisso `_ft4`.
- Il log di training ha due colonne in più, `secondi` (per epoca) e `memoria_MB` (picco del processo).
- I checkpoint `_ft4_s*.ckpt` (circa 120 MB l'uno) restano fuori da git, in `experiments/checkpoints/`.
- `finetune_eval.py` scrive `experiments/final/finetune_test.csv`, `finetune_costi.csv` e
  `figures/finetune_costo_vs_recall.png`. Come per `final_test.csv`, si ferma se il file esiste già.
  `final_test.csv` non viene toccato.

Risultati sul test (media ± deviazione standard su 3 seed):

| Modello | classe R@10 | esatto R@10 | classe R@10 su combinazioni nuove | Parametri allenati | Tempo per epoca | Durata di una run |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| MPNet congelato (finale) | **73.68** ± 0.40 | **14.27** ± 0.27 | **14.76** ± 0.95 | 1.8 M | circa 6 s | circa 7 min |
| Ultimi 4 layer allenati | 71.54 ± 0.66 | 12.49 ± 0.10 | 10.79 ± 1.94 | 30.2 M | 234 s | circa 5 ore |

Il fine-tuning costa circa **39 volte** di più per epoca e **non migliora**: il modello va un po' peggio, in
particolare sulle combinazioni nuove. La spiegazione più probabile è l'overfitting: le frasi diverse del
train sono circa 14.000, poche per muovere 28 milioni di parametri in più. Per questo il modello finale del
progetto resta quello congelato. Il confronto sul test è solo informativo: tutte le scelte (numero di layer,
epoca migliore) sono state fatte sul validation. Lo studio completo e le decisioni sono in
`docs/roadmap_extra1_finetuning.md`.

### Script di supporto

| Script | A cosa serve |
| :--- | :--- |
| `notebooks/sanity_dati.ipynb` | controlli sui dati (allineamento video–testo, duplicati, conteggi per split) e t-SNE delle feature grezze, prima del training |
| `src/evaluation/text_diagnostics.py` | com'è organizzato lo spazio del testo, prima di qualsiasi training |
| `src/evaluation/representation_similarity.py` | CKA: quanto si somigliano le strutture dello spazio video e di quello testo |
| `src/evaluation/metrics.py` | R@K e rango mediano, usati da tutti gli script |

## Struttura della repo

```
.
├── README.md                  # questo file
├── LICENSE                    # MIT
├── environment.yml            # ambiente conda
├── src/
│   ├── datasets/              # dai video alle feature: download, taglio, split, feature video e testo
│   │   ├── epic-kitchens-100-annotations/     # annotazioni ufficiali (CSV di retrieval, classi di verbi e nomi)
│   │   ├── epic-kitchens-download-scripts/    # downloader ufficiale + parallel_download.py
│   │   └── dataset-exploration/               # conteggi iniziali per partecipante
│   ├── models/                # encoder congelati (timesformer.py, text_encoders.py), teste MLP (heads.py), ultimi layer di MPNet allenabili (text_finetune.py)
│   ├── training/              # loss, LightningModule, train.py, grid.py, overfit_check.py
│   ├── evaluation/            # metriche, baseline, ridge, valutazione sul test, figure, analisi, zero-shot, demo
│   └── utils/                 # caricamento delle feature e Dataset delle coppie video–testo
├── experiments/
│   ├── configs/               # final.yaml (modello finale), grid.yaml (griglia di P4), finetune.yaml (extra: fine-tuning)
│   ├── final/                 # modelli congelati (6 .ckpt + manifest.json) e risultati sul test (anche del fine-tuning)
│   ├── results/               # CSV di riepilogo: baseline, ridge, griglia, seed, confronto encoder
│   ├── demo/clips.csv         # clip della demo: frase, link Pexels, taglio
│   ├── archivio_v1/           # risultati della prima versione della pipeline (prima del refactor con Lightning)
│   ├── checkpoints/           # tutti i checkpoint di train.py          (fuori da git)
│   └── logs/                  # un CSV per run, una riga per epoca      (fuori da git)
├── figures/                   # tutti i grafici; il prefisso dice da dove vengono (vedi sotto)
│   └── figures4p/             # figure dello studio pilota su 4 partecipanti
├── notebooks/sanity_dati.ipynb   # controlli sui dati e t-SNE delle feature grezze
├── docs/
│   ├── REPORT.md              # relazione del progetto
│   ├── roadmap_fase5.md       # diario di lavoro: decisioni e risultati passo per passo
│   ├── roadmap_p6_test.md     # protocollo della valutazione sul test, fissato prima di eseguirla
│   └── roadmap_extra1_finetuning.md   # extra: studio, decisioni e passi del fine-tuning parziale
├── data/                      # feature, split, clip della demo                (fuori da git)
└── .github/workflows/pylint.yml  # pylint automatico sulle pull request verso main
```

Le figure in `figures/` hanno un prefisso che dice quale passo della pipeline le produce:

| Prefisso | Passo | Script |
| :--- | :--- | :--- |
| `dati_`, `tsne_val_` | dati e feature grezze | `notebooks/sanity_dati.ipynb` |
| `training_` | curve di una run | `plot_training.py` |
| `griglia_` | scelta degli iperparametri | `grid_results.py` |
| `test_` | risultati sul test | `final_figures.py` |
| `tsne_*_test` | spazio appreso | `plot_tsne.py` |
| `analisi_` | analisi degli errori | `error_analysis.py` |
| `zero_shot_`, `demo_` | zero-shot su sinonimi e clip esterne | `zero_shot_sinonimi.py`, `demo_clip_esterne.py` |
| `finetune_` | costo e guadagno del fine-tuning | `finetune_eval.py` |

## Licenze

- **Codice** di questa repo: licenza MIT, vedi [LICENSE](LICENSE).
- **EPIC-KITCHENS-100** (video e annotazioni, incluse quelle in `src/datasets/epic-kitchens-100-annotations/`):
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), copyright degli autori del dataset,
  solo uso non commerciale e con attribuzione; testo in `src/datasets/epic-kitchens-100-annotations/license.txt`. Le feature estratte
  dai video derivano da questi dati e seguono la stessa licenza.
- **Downloader** in `src/datasets/epic-kitchens-download-scripts/`: script ufficiale di EPIC-KITCHENS,
  con l'aggiunta di `parallel_download.py`.
- **Clip della demo**: video da [Pexels](https://www.pexels.com/license/), con la licenza Pexels. Non
  sono su git: link e licenza di ogni clip sono in `experiments/demo/clips.csv`.
- **Modelli pre-addestrati** (TimeSformer, MPNet, BERT): scaricati da Hugging Face al primo uso, ognuno
  con la licenza indicata nella sua pagina; i loro pesi non sono redistribuiti in questa repo.

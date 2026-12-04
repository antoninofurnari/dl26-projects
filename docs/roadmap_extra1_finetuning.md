# Roadmap Extra 1: fine-tuning parziale di MPNet

Obiettivo extra della traccia:

> *Transition from frozen encoders to full model fine-tuning noting improvements versus massive
> computational cost increases.*

Stato: **progettazione fatta (2026-12-01); F0–F6 fatti (2026-12-04), prossimo passo F7.** Si procede
un passo alla volta (F0 → F7), con una verifica dopo ogni passo.

Vincolo: il progetto è già pubblicato, quindi l'Extra 1 **aggiunge** file e opzioni senza cambiare
il comportamento di quelli esistenti. Con `--finetune-layers 0` (default) `train.py` fa esattamente
quello che fa oggi; `RetrievalTask`, `FeaturePairs`, i checkpoint e i CSV dei risultati non cambiano.

---

## 1. Studio

### Domanda

Se si lasciano allenare anche gli ultimi layer dell'encoder di testo, il retrieval migliora? E quanto
costa in più rispetto a tenere tutto congelato?

### Perché solo il testo, e solo gli ultimi layer

- **Video:** il fine-tuning di TimeSformer richiederebbe i video grezzi, cancellati dopo l'estrazione
  delle feature (andrebbero riscaricati circa 1.1 TB e ritagliati, circa 38 h dal `pipeline.log`), e
  una GPU. Non si fa: si dichiara nei limiti del report. L'opzione "misurare solo il costo del video"
  è stata scartata.
- **Testo:** le frasi sono già in `data/splits/split.csv` e MPNet gira su CPU.
- **Ultimi layer:** in un transformer gli ultimi layer sono i più specifici del compito di
  pre-addestramento, i primi codificano la lingua in generale. Sbloccare gli ultimi N è la forma
  standard di fine-tuning parziale.

### Numeri misurati (benchmark del 2026-12-01)

Ambiente del progetto (torch 2.14.1, transformers 5.20.2, sentence-transformers 6.2.0), **CPU**,
un batch reale da 256 frasi del train (lunghezza con padding: 12 token), media di 5 ripetizioni.

| Cosa si allena | Parametri allenabili | Forward + backward (batch 256) | Epoca (221 batch) | Rispetto a oggi |
| :--- | :---: | :---: | :---: | :---: |
| Solo teste MLP (oggi) | ~1.8 M | — | **~5.5 s** (da wandb) | 1× |
| + ultimo layer di MPNet (N = 1) | ~8.9 M | 229 ms | **~51 s** | ~9× |
| + ultimi 2 layer (N = 2) | ~16 M | 472 ms | **~1.7 min** | ~19× |
| + ultimi 4 layer (N = 4) | ~30 M | 1031 ms | ~3.8 min | ~41× |
| MPNet intero | ~111 M | 4582 ms | **~17 min** | ~185× |

- MPNet ha 109.5 M parametri, 7.09 M per layer; le teste MLP circa 1.8 M.
- Il tempo per epoca delle teste viene dalle 3 run finali su wandb (5–8 min per 53–82 epoche).
- Solo forward di MPNet intero sullo stesso batch: 1025 ms.

### L'idea che lo rende possibile su CPU

I primi 12 − N layer restano congelati, quindi per la stessa frase danno sempre lo stesso output. Si
calcola **una volta sola** l'output del layer 12 − N per ogni frase unica e lo si salva (come le
feature); a ogni passo di training si eseguono solo gli N layer sbloccati.

Verificato nel benchmark: partendo dall'output salvato del layer 12 − N, gli ultimi N layer ridanno
**esattamente** il `last_hidden_state` di MPNet completo (differenza massima 0.0, per N = 1, 2, 4).

Dettagli tecnici necessari (transformers 5.20.2, `models/mpnet/modeling_mpnet.py`):
- la maschera di attenzione si costruisce con
  `transformers.masking_utils.create_bidirectional_mask(config=..., inputs_embeds=..., attention_mask=...)`
  (`get_extended_attention_mask` non esiste più nella versione 5);
- `MPNetEncoder` calcola il bias di posizione relativa **una volta** con
  `encoder.compute_position_bias(hidden_states)` e lo passa a ogni layer:
  `layer(hidden_states, attention_mask, position_bias=...)`. Il bias dipende da
  `relative_attention_bias`, che resta congelato: va calcolato con `.detach()`;
- la catena di `all-mpnet-base-v2` in sentence-transformers è
  `Transformer → Pooling(mean) → Normalize`: media sui token veri, poi L2.

Dimensioni utili: 14.078 frasi uniche nel train (3.606 nel val, 3.835 nel test), 6.2 token in media,
21 al massimo. La cache occupa circa 0.4 GB per ogni N (float32, senza padding).

### Rischi

- **Overfitting:** 14k frasi uniche sono poche per milioni di parametri in più. Il fine-tuning
  potrebbe non migliorare: è comunque un risultato da riportare.
- **Il test è già stato visto:** come per BERT in P5, il confronto sul test è **informativo**. Tutte
  le scelte (N, epoca migliore) si fanno sul val; il modello finale del progetto resta quello
  congelato.
- **Dipendenza dalla versione:** le due funzioni interne sopra sono di transformers 5.20.2, fissata
  in `environment.yml`.

---

## 2. Progettazione

### La catena del testo, prima e dopo

```
OGGI (congelato)
frase → [MPNet 12 layer] → media token → L2 → standardizza → testa testo → z_t
        └──────────── calcolato una volta, salvato in mpnet.npz ────────┘

FINE-TUNING (N layer sbloccati)
frase → [MPNet layer 1..12−N] → cache su disco                       (una volta sola)
                 cache → [layer 12−N+1..12] → media token → L2 → standardizza → testa testo → z_t
                          └──── allenati ────┘                                 └ allenata ┘
```

Il ramo video non cambia. All'epoca 0 il modello parte identico a quello congelato: l'unica
differenza è che N layer di MPNet possono muoversi.

### File

| File | Nuovo / modificato | Cosa fa |
| :--- | :---: | :--- |
| `src/datasets/extract_text_hidden.py` | nuovo | per ogni frase unica di `split.csv`: output del layer 12 − N + maschera → `data/features/text/mpnet_hidden_L{12−N}.npz`; controlla che i layer restanti ridiano `mpnet.npz` |
| `src/models/text_finetune.py` | nuovo | `MpnetTail`: gli ultimi N layer di MPNet con i pesi pre-addestrati, poi media sui token e L2 |
| `src/utils/dataset.py` | modificato | nuovo Dataset `HiddenPairs`: restituisce (video, indice della frase, etichetta); gli hidden state stanno in memoria una volta per frase unica |
| `src/training/task.py` | modificato | `FinetuneTask(RetrievalTask)`: aggiunge `MpnetTail` e un gruppo di parametri in AdamW con `lr_text`. `RetrievalTask` non cambia, i checkpoint vecchi restano validi |
| `src/training/callbacks.py` | modificato | registra tempo per epoca e memoria di picco (servono alla tabella dei costi) |
| `src/training/train.py` | modificato | opzioni `--finetune-layers N` (0 = come oggi) e `--lr-text`; nome della run con suffisso `_ft{N}` |
| `experiments/configs/finetune.yaml` | nuovo | `final.yaml` + `finetune_layers` + `lr_text` |
| `src/evaluation/finetune_eval.py` | nuovo | valutazione una volta sul test → `experiments/final/finetune_test.csv` (`final_test.csv` non si tocca), tabella dei costi, figura "R@10 contro costo" |

### Decisioni (F0, prese il 2026-12-03)

| # | Decisione | Opzioni | Scelta |
| :---: | :--- | :--- | :--- |
| D1 | Quali N provare | {1, 2} oppure {1, 2, 4} | **N = 4** (solo questo): ~3.8 min per epoca, ~3–4 h per run |
| D2 | Learning rate di MPNet | 1e-5, oppure {1e-5, 3e-5} | **1e-5**, valore standard; le teste restano a 1e-4 |
| D3 | Da dove partono le teste | da zero (come `final.yaml`) oppure dal checkpoint `classe_s{seed}` | **da zero**: l'unica differenza con il congelato sono gli N layer, confronto pulito |
| D4 | Standardizzazione del testo | statistiche del train di oggi, fisse, oppure ricalcolate | **fisse**: all'inizio coincide con il congelato, le teste si adattano |
| D5 | Dropout dentro MPNet | attivo (0.1, standard) oppure spento | **attivo**: pratica normale del fine-tuning |

Scelte dell'utente: N = 4, lr MPNet 1e-5, teste da zero, statistiche fisse, dropout attivo. Con un solo
N non c'è il passo di scelta di N: si allena N = 4 e basta.

Il resto della config è quello di `experiments/configs/final.yaml`: MPNet, H = 1024, d = 128,
dropout 0.3, lr teste 1e-4, weight decay 1e-2, batch 256, τ fissa, loss `classe`, early stopping sul
val (classe R@10, patience 10), CPU.

---

## 3. Roadmap di implementazione

Un file per passo; dopo ogni passo ci si ferma per la verifica.

| Passo | Cosa | Controllo di "fatto" | Tempo macchina |
| :---: | :--- | :--- | :---: |
| **F0** ✅ | Decisioni D1–D5 scritte qui, **prima** di allenare | commit | — |
| **F1** ✅ | `extract_text_hidden.py` + cache per N = 4 | i layer restanti ridanno `mpnet.npz`: differenza massima 5e-7 | ~2 min |
| **F2** ✅ | `text_finetune.py` (`MpnetTail`) | stesso output di MPNet completo su un batch | — |
| **F3** ✅ | `HiddenPairs` in `dataset.py` + `FinetuneTask` in `task.py` | con `lr_text = 0` le prime epoche coincidono con il modello congelato | — |
| **F4** ✅ | `train.py` (`--finetune-layers`, `--lr-text`) + tempo e memoria in `callbacks.py` | `overfit_check` con N = 4 memorizza 256 coppie; run di prova di 2 epoche | ~5 min |
| **F5** ✅ | Esperimenti sul val: N = 4 ai seed 0, 1 e 2 | tabella sul val, media ± std | **~4–6 h** (una notte) |
| **F6** ✅ | `finetune_eval.py`: **una volta** sul test, tabella dei costi, figura | `finetune_test.csv` + figura | ~5 min |
| **F7** | README (riga nella pipeline) e risultati annotati per il report | — | — |

### Risultato atteso per il report

| Modello | classe R@10 (test) | esatto R@10 | Parametri allenabili | Tempo/epoca | Training totale | Memoria di picco |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Congelato (finale) | 73.68 ± 0.40 | 14.27 ± 0.27 | 1.8 M | 5.5 s | ~6 min | da misurare |
| Fine-tuning N = 4 | ? | ? | ? | ? | ? | ? |
| MPNet intero | non allenato | — | 111 M | ~17 min (misurato) | stima | — |

Più una figura "guadagno in R@10 contro costo".

---

## Nota: Extra 2 (analisi delle coppie confuse)

Già fatto in `src/evaluation/error_analysis.py` (`figures/analisi_coppie_confuse.png`,
`analisi_tipi_di_errore.png`, `analisi_recall_per_verbo.png`, `analisi_recall_per_frequenza.png`).
Rifinitura facoltativa: la traccia dice *"consistently"*, ma le figure usano solo il seed 0; si può
controllare che le coppie più confuse restino le stesse con i seed 1 e 2.

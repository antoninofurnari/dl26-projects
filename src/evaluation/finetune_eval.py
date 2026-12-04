"""Valutazione sul test del fine-tuning parziale di MPNet (Extra 1), e tabella dei costi.

Confronta il modello finale (encoder congelato, MLP loss classe) con la stessa config con gli
ultimi 4 layer di MPNet allenabili (--finetune-layers 4). Come per BERT in P5 il confronto sul
test e' informativo: tutte le scelte (N, epoca migliore) sono state fatte sul val e il modello
finale del progetto resta quello congelato.

Modelli valutati: i 3 checkpoint experiments/checkpoints/<run>_ft4_s{0,1,2}.ckpt (epoca migliore
sul val). Stesse metriche e sottoinsiemi zero-shot di evaluate_test.py (ne riusa le funzioni).
Il modello congelato non si rivaluta: si legge da experiments/final/final_test.csv.

Costi: parametri allenabili, secondi per epoca, durata del training e memoria di picco.
- fine-tuning: dalle colonne secondi e memoria_MB dei log di training (experiments/logs/);
- congelato: durata dalle run finali su wandb (RUNTIME_FROZEN); la memoria non era stata misurata.

Output:
- experiments/final/finetune_test.csv: righe dei 3 seed, media e dev. std (stesse colonne di
  final_test.csv). Se esiste gia' lo script si ferma: il test si valuta una volta sola.
- experiments/final/finetune_costi.csv: tabella dei costi.
- figures/finetune_costo_vs_recall.png: R@10 sul test contro il tempo di training.

Uso:
    python src/evaluation/finetune_eval.py
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
# pylint: disable=wrong-import-position
from evaluation.evaluate_test import (  # noqa: E402
    FINAL, aggregate, metrics_from_ranks, ranks_of, zero_shot_masks)
from evaluation.metrics import class_relevance, exact_relevance  # noqa: E402
from evaluation.plot_training import GRID, INK, INK_MUTED, clean_axes, plt  # noqa: E402
from training.task import FinetuneTask, RetrievalTask  # noqa: E402
from training.train import CKPT_DIR, LOG_DIR  # noqa: E402
from utils.dataset import HiddenPairs, pad_collate  # noqa: E402
from utils.features import load_pair, write_csv  # noqa: E402

LAYERS = 12 - 4                     # layer congelati con N = 4: cache mpnet_hidden_L8.npz
RUN = "mpnet_h1024_d128_p0.3_lr0.0001_b256_taufix_posclasse"
SEEDS = (0, 1, 2)
OUT = FINAL / "finetune_test.csv"
OUT_COSTS = FINAL / "finetune_costi.csv"
FIG = ROOT / "figures/finetune_costo_vs_recall.png"
BATCH = 256
# durata (secondi) delle 3 run finali congelate, dal riepilogo wandb (_runtime, include
# l'avvio e la validazione a ogni epoca); le epoche si leggono dal loro log di training
RUNTIME_FROZEN = {0: 405, 1: 479, 2: 280}
FROZEN, FINETUNE = "#2a78d6", "#7b4fb8"


@torch.no_grad()
def embed_test(task, ds_test):
    """Embedding (z_v, z_t) di tutto il test con un FinetuneTask, in eval (niente dropout)."""
    task.eval()
    z_v, z_t = [], []
    for video, text, _ in DataLoader(ds_test, batch_size=BATCH, collate_fn=pad_collate):
        v, t = task(video, text)
        z_v.append(v)
        z_t.append(t)
    return torch.cat(z_v), torch.cat(z_t)


def finetune_rows():
    """Righe del test dei 3 seed (e le loro medie) con le funzioni di evaluate_test.py."""
    _, _, meta_tr = load_pair("mpnet", "train")
    rows, relevance, masks = [], None, None
    for seed in SEEDS:
        ckpt = CKPT_DIR / f"{RUN}_ft4_s{seed}.ckpt"
        task = FinetuneTask.load_from_checkpoint(ckpt, map_location="cpu")
        # statistiche del train salvate nel checkpoint: le stesse usate in training
        stats = {"video": task.stats("video"), "text": task.stats("text")}
        ds_test = HiddenPairs("test", LAYERS, stats=stats)
        if relevance is None:
            relevance = {"esatto": exact_relevance(len(ds_test)),
                         "classe": class_relevance(ds_test.meta["verb_class"],
                                                   ds_test.meta["noun_class"])}
            masks = zero_shot_masks(meta_tr, ds_test.meta)
        z_v, z_t = embed_test(task, ds_test)
        sim = (z_t @ z_v.T).numpy()
        row = {"modello": "mlp_classe_ft4", "seed": seed, "dettagli": ckpt.name,
               **metrics_from_ranks(ranks_of(sim, relevance), masks)}
        rows.append(row)
        print(f"  seed {seed}: esatto R@10 {row['esatto_R@10']:.2f}  "
              f"classe R@10 {row['classe_R@10']:.2f}")
    return rows + aggregate(rows, "mlp_classe_ft4")


def read_frozen():
    """Righe media e std di mlp_classe (congelato) da final_test.csv."""
    with open(FINAL / "final_test.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["modello"] == "mlp_classe"]
    return {r["seed"]: r for r in rows}


def log_rows(suffix, seed):
    """Righe del log di training di una run (stesso formato per congelato e fine-tuning)."""
    with open(LOG_DIR / f"train_{RUN}{suffix}_s{seed}.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def count_trainable(task):
    """Parametri allenabili: teste (e strati di MPNet per il fine-tuning); tau e' fissa."""
    return sum(p.numel() for p in task.parameters() if p.requires_grad)


def cost_rows():
    """Tabella dei costi: una riga per modello (media sui 3 seed)."""
    frozen = RetrievalTask.load_from_checkpoint(FINAL / "classe_s0.ckpt", map_location="cpu")
    tuned = FinetuneTask.load_from_checkpoint(CKPT_DIR / f"{RUN}_ft4_s0.ckpt", map_location="cpu")
    frozen_logs = [log_rows("", s) for s in SEEDS]
    tuned_logs = [log_rows("_ft4", s) for s in SEEDS]
    frozen_secs = [RUNTIME_FROZEN[s] for s in SEEDS]
    tuned_secs = [sum(float(r["secondi"]) for r in log) for log in tuned_logs]
    epochs = lambda logs: float(np.mean([len(log) for log in logs]))  # noqa: E731
    return [
        {"modello": "congelato", "parametri_allenabili": count_trainable(frozen),
         "epoche": round(epochs(frozen_logs), 1),
         "secondi_per_epoca": round(sum(frozen_secs) / sum(len(log) for log in frozen_logs), 1),
         "ore_per_run": round(float(np.mean(frozen_secs)) / 3600, 2), "memoria_MB": ""},
        {"modello": "fine-tuning N=4", "parametri_allenabili": count_trainable(tuned),
         "epoche": round(epochs(tuned_logs), 1),
         "secondi_per_epoca": round(sum(tuned_secs) / sum(len(log) for log in tuned_logs), 1),
         "ore_per_run": round(float(np.mean(tuned_secs)) / 3600, 2),
         "memoria_MB": round(float(np.mean([float(log[-1]["memoria_MB"])
                                            for log in tuned_logs])))},
    ]


def plot_cost(frozen, tuned, costs, out):
    """R@10 sul test contro le ore di training per run (scala log): due pannelli, esatto e classe."""
    hours = {"congelato": costs[0]["ore_per_run"], "fine-tuning N=4": costs[1]["ore_per_run"]}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    for ax, (tag, title) in zip(axes, (("classe", "giusto = classe (verbo + nome)"),
                                       ("esatto", "giusto = stessa clip"))):
        key = f"{tag}_R@10"
        for name, rows, color in (("congelato", frozen, FROZEN),
                                  ("fine-tuning N=4", tuned, FINETUNE)):
            mean, std = float(rows["media"][key]), float(rows["std"][key])
            ax.errorbar(hours[name], mean, yerr=std, fmt="o", color=color, markersize=9,
                        markeredgecolor="white", markeredgewidth=1.5, capsize=4, linewidth=2)
            ax.annotate(f"{name}\n{mean:.1f} ± {std:.1f}", (hours[name], mean),
                        textcoords="offset points", xytext=(16, 0), ha="left",
                        va="center", fontsize=9, color=INK)
        ax.set_xscale("log")
        ax.set_xlim(0.05, 40)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - (hi - lo) * 0.15, hi + (hi - lo) * 0.25)
        ax.set_xticks([0.1, 1, 10])
        ax.set_xticklabels(["0.1", "1", "10"])
        ax.set_title(f"R@10 sul test, {title}", loc="left", fontsize=11, color=INK)
        ax.set_xlabel("ore di training per run (scala logaritmica)", color=INK_MUTED)
        ax.set_ylabel("R@10 (%)", color=INK_MUTED)
        clean_axes(ax, "both")
        ax.axvline(0, color=GRID)
    fig.suptitle("Fine-tuning parziale di MPNet: costo contro guadagno (media ± dev. std su 3 seed)",
                 x=0.01, ha="left", fontsize=10, color=INK_MUTED)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    """Valuta i 3 modelli fine-tuned sul test una volta sola e scrive tabelle e figura."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--overwrite", action="store_true",
                        help="riscrive finetune_test.csv (solo per rigenerare lo stesso risultato)")
    args = parser.parse_args()
    if OUT.exists() and not args.overwrite:
        raise SystemExit(f"{OUT} esiste gia': il test si valuta una volta sola")

    print("test, fine-tuning N = 4:")
    rows = finetune_rows()
    write_csv(OUT, rows)
    print(f"salvato: {OUT}")

    costs = cost_rows()
    write_csv(OUT_COSTS, costs)
    print(f"salvato: {OUT_COSTS}")

    frozen = read_frozen()
    tuned = {r["seed"]: r for r in rows if r["seed"] in ("media", "std")}
    print(f"\n{'modello':18}{'esatto R@10':>16}{'classe R@10':>16}{'nuove classe R@10':>20}")
    for name, res in (("congelato", frozen), ("fine-tuning N=4", tuned)):
        cells = [f"{float(res['media'][k]):.2f} ± {float(res['std'][k]):.2f}"
                 for k in ("esatto_R@10", "classe_R@10", "nuove_classe_R@10")]
        print(f"{name:18}" + "".join(f"{c:>{w}}" for c, w in zip(cells, (16, 16, 20))))
    print()
    for c in costs:
        print(c)
    plot_cost(frozen, tuned, costs, FIG)
    print(f"salvato: {FIG}")


if __name__ == "__main__":
    main()

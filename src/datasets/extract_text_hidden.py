"""Salva l'output intermedio di MPNet (layer 12 - N) per ogni frase unica, per il fine-tuning.

MPNet ha 12 layer. Nel fine-tuning parziale si allenano solo gli ultimi N: i primi 12 - N restano
congelati, quindi per la stessa frase danno sempre lo stesso risultato. Lo calcoliamo una volta
sola qui e lo salviamo; durante il training si eseguono solo gli ultimi N layer.

Legge le frasi da data/splits/split.csv (train, val e test), come extract_text_features.py.

Output: data/features/text/mpnet_hidden_L<12-N>.npz con
    hidden     (token totali, 768)  output del layer 12 - N, token di tutte le frasi uno dopo l'altro
    lengths    (n frasi,)           quanti token ha ogni frase (senza padding)
    narration  (n frasi,)           le frasi uniche, in ordine alfabetico
La frase i occupa le righe da sum(lengths[:i]) a sum(lengths[:i + 1]) di hidden.

Controllo finale: dagli hidden salvati, gli ultimi N layer + media dei token + normalizzazione L2
devono dare gli stessi vettori di data/features/text/mpnet.npz.

Uso:
    python src/datasets/extract_text_hidden.py --layers 4
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers.masking_utils import create_bidirectional_mask

ROOT = Path(__file__).resolve().parents[2]
SPLIT = ROOT / "data/splits/split.csv"
TEXT_DIR = ROOT / "data/features/text"
CHECKPOINT = "sentence-transformers/all-mpnet-base-v2"
N_LAYERS = 12


def load_unique_narrations():
    """Frasi uniche di split.csv, in ordine alfabetico."""
    with open(SPLIT, newline="", encoding="utf-8") as f:
        return sorted({r["narration"] for r in csv.DictReader(f)})


@torch.no_grad()
def hidden_batch(model, texts, keep):
    """Output del layer `keep` (0 = solo embedding) per un batch di frasi: (batch, token, 768), maschera."""
    tokens = model.tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    out = model[0].auto_model(**tokens, output_hidden_states=True)
    # hidden_states[0] e' l'output degli embedding, hidden_states[k] quello del layer k
    return out.hidden_states[keep], tokens["attention_mask"]


@torch.no_grad()
def run_last_layers(mpnet, hidden, mask, keep):
    """Ultimi 12 - keep layer di MPNet, poi media sui token veri e norma L2: (batch, 768)."""
    attn = create_bidirectional_mask(config=mpnet.config, inputs_embeds=hidden, attention_mask=mask)
    bias = mpnet.encoder.compute_position_bias(hidden)
    for layer in mpnet.encoder.layer[keep:]:
        hidden = layer(hidden, attn, bias)[0]
    m = mask.unsqueeze(-1).float()
    mean = (hidden * m).sum(1) / m.sum(1)
    return torch.nn.functional.normalize(mean, dim=1)


def main():
    """Estrae gli hidden state, li salva e controlla che gli ultimi N layer ridiano mpnet.npz."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layers", type=int, default=4, help="N: layer finali che si allenano")
    parser.add_argument("--batch", type=int, default=256, help="frasi per batch")
    args = parser.parse_args()
    keep = N_LAYERS - args.layers                      # layer congelati
    if not 1 <= args.layers <= N_LAYERS:
        raise ValueError(f"--layers deve stare tra 1 e {N_LAYERS}")

    texts = load_unique_narrations()
    print(f"frasi uniche: {len(texts)} | layer congelati: {keep}, allenati: {args.layers}")
    model = SentenceTransformer(CHECKPOINT, device="cpu")
    model.eval()
    mpnet = model[0].auto_model

    hidden_list, lengths = [], []
    for start in range(0, len(texts), args.batch):
        hidden, mask = hidden_batch(model, texts[start:start + args.batch], keep)
        for h, m in zip(hidden, mask):
            n = int(m.sum())
            hidden_list.append(h[:n].numpy())          # via il padding
            lengths.append(n)
        print(f"  [{min(start + args.batch, len(texts))}/{len(texts)}] frasi")
    hidden_all = np.concatenate(hidden_list).astype(np.float32)

    out = TEXT_DIR / f"mpnet_hidden_L{keep}.npz"
    np.savez(out, hidden=hidden_all, lengths=np.array(lengths), narration=np.array(texts))
    print(f"salvato: {out} {hidden_all.shape} ({out.stat().st_size / 1e6:.0f} MB)")

    # controllo: dagli hidden salvati, gli ultimi N layer devono ridare mpnet.npz
    ref = np.load(TEXT_DIR / "mpnet.npz")
    ref_by_text = dict(zip(ref["narration"], ref["features"]))
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    worst = 0.0
    for start in range(0, len(texts), args.batch):
        idx = range(start, min(start + args.batch, len(texts)))
        longest = max(lengths[i] for i in idx)
        h = torch.zeros(len(idx), longest, hidden_all.shape[1])
        mask = torch.zeros(len(idx), longest, dtype=torch.long)
        for row, i in enumerate(idx):
            h[row, :lengths[i]] = torch.from_numpy(hidden_all[offsets[i]:offsets[i + 1]])
            mask[row, :lengths[i]] = 1
        z = run_last_layers(mpnet, h, mask, keep).numpy()
        expected = np.stack([ref_by_text[texts[i]] for i in idx])
        worst = max(worst, float(np.abs(z - expected).max()))
    print(f"controllo: differenza massima con mpnet.npz = {worst:.2e}")
    if worst > 1e-4:
        print("ATTENZIONE: differenza troppo grande, qualcosa non torna")
        sys.exit(1)
    print("ok")


if __name__ == "__main__":
    main()

"""Ultimi layer di MPNet allenabili, per il fine-tuning parziale dell'encoder di testo.

MpnetTail riceve l'output del layer 12 - N (salvato da datasets/extract_text_hidden.py) e fa
quello che fanno gli ultimi N layer di MPNet: li esegue, fa la media sui token veri e normalizza
L2, come la catena di sentence-transformers (Transformer -> mean pooling -> Normalize).
I pesi partono da quelli pre-addestrati di all-mpnet-base-v2, quindi all'inizio l'output coincide
con quello delle feature congelate (mpnet.npz).

Si allenano solo gli N layer: la tabella del bias di posizione relativa resta congelata.
I layer hanno il dropout di MPNet (0.1), attivo con .train() e spento con .eval().
"""
# le dipendenze di deep learning non sono installate nel runner di CI (pylint)
# pylint: disable=import-error
import torch
from torch import nn
from transformers import AutoModel
from transformers.masking_utils import create_bidirectional_mask

CHECKPOINT = "sentence-transformers/all-mpnet-base-v2"


class MpnetTail(nn.Module):
    """Gli ultimi `layers` layer di MPNet + media dei token + norma L2.

    layers: quanti layer finali tenere (e allenare), da 1 a 12.
    forward(hidden, mask): hidden (batch, token, 768) = output del layer 12 - layers,
    mask (batch, token) con 1 sui token veri e 0 sul padding; ritorna (batch, 768) con norma 1.
    """

    def __init__(self, layers):
        super().__init__()
        mpnet = AutoModel.from_pretrained(CHECKPOINT)   # carica mpnet preaddestrato
        n_total = len(mpnet.encoder.layer)
        if not 1 <= layers <= n_total:
            raise ValueError(f"layers deve stare tra 1 e {n_total}, ricevuto {layers}")
        self.config = mpnet.config
        # dell'encoder si tengono solo gli ultimi layer e la tabella del bias di posizione
        self.encoder = mpnet.encoder
        self.encoder.layer = nn.ModuleList(list(self.encoder.layer)[n_total - layers:])
        self.encoder.relative_attention_bias.requires_grad_(False)

    def forward(self, hidden, mask):  # pylint: disable=arguments-differ
        """Esegue i layer sugli hidden state; media dei token veri e norma L2."""
        attn = create_bidirectional_mask(
            config=self.config, inputs_embeds=hidden, attention_mask=mask)      # prednde in ingresso outputu layer 8
        bias = self.encoder.compute_position_bias(hidden)
        for layer in self.encoder.layer:
            hidden = layer(hidden, attn, bias)[0]
        m = mask.unsqueeze(-1).to(hidden.dtype)
        mean = (hidden * m).sum(1) / m.sum(1)               # media solo sui token veri. ritorna un vettore da 768 normalizzato l2
        return torch.nn.functional.normalize(mean, dim=1)

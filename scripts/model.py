#!/usr/bin/env python3
"""
A small transformer encoder over log-template sequences.

START SMALL. The week-5/6 evidence says so directly: TF-IDF with 2,482 bigram
features scored WORSE than the same model with 285 unigram features, at both
4,043 and 10,145 training examples. Capacity is not the binding constraint on
this data -- it is actively harmful.

With 10,145 training windows, a 2-layer d_model=64 encoder is roughly 150k
parameters, about 15 per training example. The default d_model=128 config
would be ~1M, which is 100 per example. Expect the week-8 size sweep to peak
early and then decline; that curve is a result worth having, not a failure.

ARCHITECTURE
------------
    template ids -> embedding + learned positional encoding
                 -> N transformer encoder layers (pre-norm)
                 -> masked mean pooling over real (non-pad) positions
                 -> [pooled | auxiliary features] -> linear -> 1 logit

Masked mean pooling, not the first token: there is no [CLS] here, and padded
positions must not contribute to the average or short windows in a batch with
long ones get their representation diluted.

Pre-norm (norm_first=True) because post-norm transformers need learning-rate
warmup to train stably at this depth, and that is one more thing to get wrong.
"""

import torch
import torch.nn as nn

from seq_dataset import N_AUX, PAD_ID


class LogTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=64, nhead=4, num_layers=2,
                 dim_feedforward=None, dropout=0.1, max_len=512, use_aux=True):
        super().__init__()
        if dim_feedforward is None:
            dim_feedforward = 4 * d_model
        self.use_aux = use_aux
        self.d_model = d_model

        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.pos = nn.Embedding(max_len, d_model)
        self.drop = nn.Dropout(dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, norm_first=True,
            activation="gelu",
        )
        # enable_nested_tensor is incompatible with norm_first and only emits a
        # warning; disabling it explicitly keeps the output clean.
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers,
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

        head_in = d_model + (N_AUX if use_aux else 0)
        self.head = nn.Sequential(
            nn.Linear(head_in, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
            if m.padding_idx is not None:
                with torch.no_grad():
                    m.weight[m.padding_idx].fill_(0)

    def forward(self, ids, pad_mask, aux):
        B, L = ids.shape
        pos_ids = torch.arange(L, device=ids.device).clamp_max(self.pos.num_embeddings - 1)
        x = self.drop(self.embed(ids) + self.pos(pos_ids)[None, :, :])
        x = self.encoder(x, src_key_padding_mask=pad_mask)
        x = self.norm(x)

        # masked mean over real positions
        keep = (~pad_mask).unsqueeze(-1).float()
        pooled = (x * keep).sum(1) / keep.sum(1).clamp(min=1.0)

        if self.use_aux:
            pooled = torch.cat([pooled, aux], dim=-1)
        return self.head(pooled).squeeze(-1)

    def n_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    for d, n in [(32, 2), (64, 2), (128, 4), (256, 4)]:
        m = LogTransformer(411, d_model=d, num_layers=n,
                           nhead=max(2, d // 32))
        print(f"  d_model={d:<4} layers={n}  ->  {m.n_params():>10,} parameters"
              f"   ({m.n_params()/10145:>7.1f} per training example)")

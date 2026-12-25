#!/usr/bin/env python3
"""
Sequences of template IDs -> padded tensors a transformer can consume.

THREE DECISIONS LIVE HERE, AND ALL THREE ARE LOAD-BEARING
---------------------------------------------------------

1. VOCABULARY IS BUILT FROM TRAIN ONLY.
   Building it from the whole dataset would leak evaluation data into the
   model's input representation. Train has 285 of BGL's 409 templates; the
   other 124 appear only later in time and must be handled as unknown.

2. UNSEEN TEMPLATES.
   Week 2 found that on HDFS, 57.7% of blocks with a novel sequence were
   anomalous against a 2.93% base rate, and week 5 found a 3.1x lift on BGL.
   Novelty is signal, not noise, so it must not be silently discarded.

     --unk-strategy unk   (default) map unseen templates to a single <UNK>
                          token. The model can learn that <UNK> is suspicious.
     --unk-strategy drop  remove them. Mostly useful as an ablation -- it
                          deletes the novelty signal, so if it scores as well,
                          novelty was not doing any work.

3. TRUNCATION: HEAD + TAIL.
   BGL windows run from 1 event to 129,607. Keeping only the first N loses
   failures that happen late in a burst; keeping only the last N loses the
   onset. Head+tail keeps both ends -- first max_len//2 and last max_len//2.

   Truncation DESTROYS LENGTH INFORMATION, and length is a strong signal here
   (flagging length > 45 alone reaches recall 0.76). A window of 9,000 events
   and one of 512 look identical after truncation. That is why auxiliary
   features exist and default to on:

     log1p(original_length)   restores what truncation removed
     fraction_unknown         the novelty signal, as a number
     log1p(distinct_templates) how varied the window is

   Pass --no-aux to turn them off. That is the clean "pure sequence model"
   configuration and a legitimate ablation -- but expect it to lose, and
   report why rather than hiding it.
"""

import csv
import math
import sys
from collections import Counter

import torch
from torch.utils.data import Dataset

csv.field_size_limit(100_000_000)

PAD_ID = 0
UNK_ID = 1
N_AUX = 3


class Vocab:
    """template id (as string) -> contiguous index. Built from TRAIN only."""

    def __init__(self, train_sequences, min_count=1):
        counts = Counter()
        for s in train_sequences:
            counts.update(s.split())
        self.itos = ["<pad>", "<unk>"]
        self.stoi = {}
        for tok, c in counts.most_common():
            if c >= min_count:
                self.stoi[tok] = len(self.itos)
                self.itos.append(tok)
        self.counts = counts

    def __len__(self):
        return len(self.itos)

    def encode(self, seq_str, strategy="unk"):
        out, n_unk = [], 0
        for tok in seq_str.split():
            idx = self.stoi.get(tok)
            if idx is None:
                n_unk += 1
                if strategy == "unk":
                    out.append(UNK_ID)
                # "drop": contribute nothing
            else:
                out.append(idx)
        return out, n_unk


def head_tail(ids, max_len):
    """Keep the first and last halves of an over-long sequence."""
    if max_len <= 0 or len(ids) <= max_len:
        return ids
    half = max_len // 2
    return ids[:half] + ids[-(max_len - half):]


class LogWindowDataset(Dataset):
    def __init__(self, rows, vocab, max_len=512, unk_strategy="unk", use_aux=True):
        self.samples = []
        self.use_aux = use_aux
        self.n_truncated = 0
        for r in rows:
            full, n_unk = vocab.encode(r["sequence"], unk_strategy)
            orig_len = len(r["sequence"].split())
            if len(full) > max_len:
                self.n_truncated += 1
            ids = head_tail(full, max_len)
            if not ids:                      # an all-unknown window under "drop"
                ids = [UNK_ID]
            aux = [
                math.log1p(orig_len),
                (n_unk / orig_len) if orig_len else 0.0,
                math.log1p(len(set(full))),
            ]
            self.samples.append((
                torch.tensor(ids, dtype=torch.long),
                torch.tensor(aux, dtype=torch.float),
                1.0 if r["label"] == "Anomaly" else 0.0,
                r["block_id"],
            ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]

    @property
    def labels(self):
        return [s[2] for s in self.samples]


def collate(batch):
    """Pad to the longest sequence IN THIS BATCH, not to max_len -- most
    windows are far shorter than the cap, so this saves a lot of compute."""
    ids, aux, y, bid = zip(*batch)
    lens = [len(t) for t in ids]
    L = max(lens)
    padded = torch.full((len(ids), L), PAD_ID, dtype=torch.long)
    for i, t in enumerate(ids):
        padded[i, :len(t)] = t
    pad_mask = padded == PAD_ID            # True where padded
    return (padded, pad_mask, torch.stack(aux),
            torch.tensor(y, dtype=torch.float), list(bid))


def load_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["label"] in ("Normal", "Anomaly")]


def describe(name, ds, vocab):
    n = len(ds)
    pos = int(sum(ds.labels))
    lens = sorted(len(s[0]) for s in ds.samples)
    p = lambda q: lens[min(int(len(lens) * q), len(lens) - 1)] if lens else 0
    print(f"  {name:<6} {n:>7,} windows  {pos:>6,} anomalous ({100*pos/max(n,1):5.2f}%)"
          f"  len p50 {p(.5):>4} p90 {p(.9):>4} max {lens[-1] if lens else 0:>4}"
          f"  truncated {ds.n_truncated:,}")


if __name__ == "__main__":
    print(__doc__)
    print("Imported by train.py; not run directly.", file=sys.stderr)

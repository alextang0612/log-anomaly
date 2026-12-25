# Week 6 — The model, and what five seeds say that one seed did not

## In plain terms

This week built the actual model: a small transformer that reads a window's
sequence of log events and decides whether it contains a failure.

**It works, and it beats the classical baseline — at ranking.** Given a set of
windows, it orders them by how suspicious they are far better than bag-of-words
does (PR-AUC 0.90 against 0.76). That gap held across every configuration tried
and every random seed, so it is real.

**It is not yet a deployable detector.** Turning a good ranking into a yes/no
answer needs a threshold, and the threshold that works best swung from 0.01 to
0.99 depending on the random seed. The model knows which windows are worse; it
does not reliably know where to draw the line. Week 7 is that problem.

One more thing worth stating: a hypothesis from the single-seed runs did not
survive repetition, and is retracted in §6 below.

---

## 1. Design decisions

| Decision | Choice | Why |
|---|---|---|
| Vocabulary | built from **train only** (287 of 409 templates) | Using all 409 would leak evaluation data into the input representation |
| Unseen templates | map to a single `<UNK>` token | Novelty is signal — 3.1× lift on BGL (week 5). `--unk-strategy drop` deletes it, as an ablation |
| Sequence length | **head + tail**, 256 each, cap 512 | First-N loses late failures, last-N loses onset. 890 training windows (8.8%) and 175 validation windows (8.1%) are affected |
| Auxiliary features | log-length, unknown fraction, distinct count — **default on** | Truncation destroys length information, and length alone reaches recall 0.76 on BGL |
| Pooling | masked mean over non-pad positions | No `[CLS]` token; padding must not dilute short windows batched with long ones |
| Imbalance | `pos_weight = 11.57` | Simplest of the three strategies week 7 compares |

### The sanity check ran first, and passed

```
OVERFIT CHECK  50 examples (25 anomalous), no regularisation
    epoch   34  loss 0.000942
  PASS
```

Fifty examples, no regularisation, loss driven below 0.001. If the model could
not memorise fifty examples, the pipeline would be broken — misaligned labels,
a wrong padding mask, gradients not reaching the embedding — and a real run
would hide which. Ten seconds to rule all of that out.

---

## 2. Results: 2 × 2 configurations, five seeds each

Validation split, BGL 5-minute windows, 2,174 windows with 93 anomalies.

| Config | Parameters | PR-AUC | F1 |
|---|---|---|---|
| **d32 / 1 layer, aux on** | 39,521 | **0.9014 ± 0.0139** | **0.8168 ± 0.0241** |
| d32 / 1 layer, no aux | 39,425 | 0.8877 ± 0.0265 | 0.7760 ± 0.0571 |
| d64 / 2 layers, no aux | 155,457 | 0.8810 ± 0.0221 | 0.7672 ± 0.0636 |
| d64 / 2 layers, aux on | 155,649 | 0.8719 ± 0.0684 | 0.7422 ± 0.1013 |
| *TF-IDF + LR (bag)* | — | *0.7560* | *0.7389* |
| *TF-IDF + LR (bigram)* | — | *0.7391* | *0.6776* |
| *marker templates* | — | — | *0.5469* |
| *trivial baselines* | — | — | *0.2635* |

Best single run (d32/l1 aux, seed 0, epoch 6, threshold 0.01):
**precision 1.0000, recall 0.6559 — 61 of 93 anomalies caught, zero false alarms.**

---

## 3. What survives repetition

**The ranking advantage.** Every configuration beats TF-IDF on PR-AUC by +0.116
to +0.145, and every one of those gaps exceeds its own seed spread. A
39,521-parameter transformer ranks log windows substantially better than
bag-of-templates.

This is the project's central question answered. Week 2 found HDFS could not
distinguish architectures; week 5 found BGL could. **On BGL, modelling the
sequence beats counting the events.**

It also strengthens the cost argument rather than complicating it: 39k
parameters is a rounding error to run, against $124 per million lines for a
frontier model that scored *worse* than logistic regression on HDFS.

---

## 4. What does not survive

**The F1 advantage is marginal.** Three of the four configurations are within
seed spread of TF-IDF's 0.7389. Only d32/l1-with-aux clears it, at +0.078
against a ±0.024 spread.

The reason is visible in the thresholds chosen across seeds for that single
configuration:

```
0.01   0.98   0.98   0.05   0.95
```

That is not tuning, it is chaos. `pos_weight=11.57` multiplies the positive
class's contribution to the loss by 11.57, which inflates predicted
probabilities and destroys calibration. The model's *ordering* is stable; where
the decision boundary lands is not.

**So the honest statement is: a good ranker, not yet a good detector.** For an
on-call system that distinction is the whole thing — a ranked list an engineer
reads top-down is useful; an alarm that fires at an unpredictable rate is not.

---

## 5. A genuinely new finding: capacity buys variance, not accuracy

| Config | Parameters | PR-AUC spread |
|---|---|---|
| d32 / 1 layer, aux on | 39,521 | **± 0.0139** |
| d64 / 2 layers, no aux | 155,457 | ± 0.0221 |
| d32 / 1 layer, no aux | 39,425 | ± 0.0265 |
| d64 / 2 layers, aux on | 155,649 | **± 0.0684** |

Four times the parameters produced **no mean improvement** and up to **five
times the seed-to-seed variance**. The smallest configuration is both the best
on average and the most reliable.

This is consistent with everything else the data has said. TF-IDF bigrams (2,482
features) scored worse than unigrams (285) at two different training-set sizes.
BGL's 10,145 training windows simply do not support much capacity, and adding it
makes results less repeatable rather than better. Week 8's size sweep should
expect a curve that peaks early and then flattens into noise.

---

## 6. Retracted: the shortcut-learning hypothesis

After the first single-seed runs, the d64/l2 configuration with auxiliary
features scored PR-AUC 0.7500 while the same model without them scored 0.9040.
Its error profile matched the length-only rule's almost exactly — high recall,
poor precision, 132 false alarms — and the conclusion drawn was that the model
had latched onto log-length as an easy shortcut and stopped learning the
sequence.

**Five seeds showed that was one bad run.** The remaining four scored 0.8989,
0.9008, 0.9111, 0.8988. The configuration is not systematically broken; it is
unstable, with 5× the variance of the smallest model.

A mechanism was constructed from a single data point and it did not survive
repetition. This is precisely what seed repeats exist to prevent, and the
original reasoning looked sound at the time — which is what makes it worth
recording rather than quietly deleting.

---

## 7. Limitations

| Limitation | Effect |
|---|---|
| 93 validation positives | Every estimate is wide. Differences below ~0.05 F1 are not interpretable |
| Threshold tuned on val, epoch selected on val, F1 reported on val | Three uses of the same data. The reported F1 is optimistic by construction; PR-AUC is the honest val metric |
| Test split untouched | Correct, and it stays that way until week 9. The reportable F1 comes from one run with the threshold fixed beforehand |
| One imbalance strategy | `pos_weight` only. Week 7 compares it against focal loss and resampling |
| One windowing | 5-minute windows. The 30-minute configuration is the literature-comparable one and has not been retrained |

---

## 8. Reproducing

```bash
python scripts/train.py --splits data/bgl5_splits --overfit 50          # always first
python scripts/train.py --splits data/bgl5_splits --d-model 32 --layers 1 --seeds 5
python scripts/train.py --splits data/bgl5_splits --d-model 32 --layers 1 --no-aux --seeds 5
python scripts/train.py --splits data/bgl5_splits --d-model 64 --layers 2 --seeds 5
python scripts/train.py --splits data/bgl5_splits --d-model 64 --layers 2 --no-aux --seeds 5
```

Roughly 4 seconds per epoch for the small configuration on an RTX 3060 Ti.

---

## 9. What didn't work

- **Trusting a single seed.** A whole mechanism was built on one run and
  retracted by five (§6). The seed repeats took twenty minutes to add and
  overturned the week's most confident conclusion.
- **`pos_weight` as the only imbalance strategy.** It fixes the loss and breaks
  the calibration, which is why the optimal threshold is unstable. Week 7's
  comparison is now a fix for a measured problem rather than a checklist item.
- **Assuming auxiliary features were necessary.** The argument was that
  truncation destroys the length signal so it must be restored. Measured across
  seeds, they make almost no reliable difference (0.9014 vs 0.8877, overlapping
  spreads). The argument was plausible and the effect was not there.

---

## Next: week 7

The threshold instability is the target. Compare `pos_weight`, focal loss, and
considered resampling — not only on F1, but on **whether the optimal threshold
is stable across seeds**, which is the property that decides whether this is
deployable.

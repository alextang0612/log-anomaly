## Week 6 — Building the model

**[week6-findings.md](week6-findings.md)** · a small transformer, and five seeds

Built the actual model: a small transformer that reads a window's sequence of
log events and decides whether it contains a failure. Ran four configurations,
five random seeds each, so that no claim rests on a lucky run.

**What was found:** it beats the classical baseline at *ranking* — given a set of
windows it orders them by suspiciousness far better than bag-of-words does
(PR-AUC 0.90 against 0.76), and that gap held across every configuration and
every seed. The winning model has **39,521 parameters**, which costs essentially
nothing to run.

But it is not yet a usable detector. Turning a good ranking into a yes/no answer
needs a threshold, and the best threshold swung from 0.01 to 0.99 depending on
the random seed. The model knows which windows are worse; it does not reliably
know where to draw the line.

Two further findings. **More capacity made things worse, not better** — four
times the parameters gave no improvement in accuracy and up to five times the
seed-to-seed variance. And a hypothesis from the first single-seed runs, that
the model was taking a shortcut by keying on window length, **did not survive
repetition and is retracted in the doc** — it was built on one bad run out of
five.

**Decided:** the smallest configuration wins on both accuracy and reliability.
Week 7 attacks the threshold instability, whose cause is the class-imbalance
weighting distorting the model's probabilities.

---

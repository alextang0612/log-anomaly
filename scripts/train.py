#!/usr/bin/env python3
"""
Train the sequence model. Weeks 6-9.

RUN THE SANITY CHECK FIRST. Always.

    python scripts/train.py --splits data/bgl5_splits --overfit 50

If it cannot memorise 50 examples the pipeline is broken -- misaligned labels,
a wrong padding mask, gradients not reaching the embedding -- and a real run
would hide which. Ten seconds now; a week of confusion in week 8 otherwise.

ONE RUN IS NOT A RESULT.

    python scripts/train.py --splits data/bgl5_splits --seeds 5

With 93 validation positives, a single seed's F1 carries several points of
noise. Differences smaller than the seed spread are not differences. Every
number that reaches the writeup should be a mean over seeds with its spread
beside it.

WHICH METRIC TO TRUST ON VAL
----------------------------
PR-AUC. It is threshold-free, so it measures how well the model RANKS windows
without also rewarding a lucky threshold.

The F1 reported here is measured at a threshold tuned on val, on val. That is
three uses of the same data -- epoch selection, threshold tuning, reporting --
and it is optimistic by construction. It is shown because it is comparable to
the baselines, which were measured the same way, but the honest F1 is the one
from a single final run on TEST with the threshold fixed beforehand.

THE BAR (BGL, 5-minute windows, validation)

    TF-IDF + logistic regression, bag        F1 0.7389   PR-AUC 0.7560
    TF-IDF + logistic regression, bigrams    F1 0.6776   PR-AUC 0.7391
    marker templates (perfect precision)     F1 0.5469
    trivial baselines                        F1 0.2635

TRIPWIRE: published work reports ~0.68 for DeepLog on time-windowed BGL. If a
configuration lands far above 0.90 F1, suspect leakage before celebrating.

Usage:
    python scripts/train.py --splits data/bgl5_splits --overfit 50
    python scripts/train.py --splits data/bgl5_splits --d-model 32 --layers 1 --no-aux --seeds 5
    python scripts/train.py --splits data/bgl5_splits --eval test --fixed-threshold 0.04
"""

import argparse
import json
import os
import random
import statistics
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import evaluate                      # noqa: E402
from model import LogTransformer                   # noqa: E402
from seq_dataset import (LogWindowDataset, Vocab, collate,  # noqa: E402
                         describe, load_rows)

BASELINES = [("TF-IDF + LR (bag)", 0.7389, 0.7560),
             ("TF-IDF + LR (bigram)", 0.6776, 0.7391),
             ("marker templates", 0.5469, None),
             ("trivial", 0.2635, None)]


def set_seed(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    scores, ys = [], []
    for ids, pad, aux, y, _ in loader:
        logits = model(ids.to(device), pad.to(device), aux.to(device))
        scores.extend(torch.sigmoid(logits).cpu().tolist())
        ys.extend(y.tolist())
    return ys, scores


def sweep_threshold(y, scores):
    best = (0.0, 0.5)
    for t in [i / 100 for i in range(1, 100)]:
        m = evaluate(y, [1 if s >= t else 0 for s in scores])
        if m["f1"] > best[0]:
            best = (m["f1"], t)
    return best


def overfit_check(args, tr_ds, vocab, device):
    set_seed(args.seed)
    model = LogTransformer(len(vocab), args.d_model, args.heads, args.layers,
                           dropout=0.0, max_len=args.max_len,
                           use_aux=not args.no_aux).to(device)
    pos = [i for i, l in enumerate(tr_ds.labels) if l == 1][:args.overfit // 2]
    neg = [i for i, l in enumerate(tr_ds.labels) if l == 0][:args.overfit - len(pos)]
    sub = Subset(tr_ds, pos + neg)
    loader = DataLoader(sub, batch_size=len(sub), shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    lossf = nn.BCEWithLogitsLoss()
    print(f"\nOVERFIT CHECK  {len(sub)} examples ({len(pos)} anomalous), "
          "no regularisation")
    model.train()
    loss = torch.tensor(1.0)
    for ep in range(1, 401):
        for ids, pad, aux, y, _ in loader:
            opt.zero_grad()
            loss = lossf(model(ids.to(device), pad.to(device), aux.to(device)),
                         y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if ep % 50 == 0 or loss.item() < 1e-3:
            print(f"    epoch {ep:>4}  loss {loss.item():.6f}")
        if loss.item() < 1e-3:
            break
    ok = loss.item() < 0.01
    print("\n  " + ("PASS -- the pipeline can learn. Run without --overfit."
                    if ok else
                    "FAIL -- cannot memorise 50 examples. Check label alignment,\n"
                    "  the padding mask, and whether gradients reach the embedding.\n"
                    "  Do not proceed."))
    return 0 if ok else 1


def train_one(args, seed, tr_ds, ev_ds, vocab, device, verbose=True):
    """Train one model. Returns (metrics dict, state_dict)."""
    set_seed(seed)
    model = LogTransformer(len(vocab), args.d_model, args.heads, args.layers,
                           dropout=args.dropout, max_len=args.max_len,
                           use_aux=not args.no_aux).to(device)

    n_pos = int(sum(tr_ds.labels))
    n_neg = len(tr_ds) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=device)

    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True,
                           collate_fn=collate)
    ev_loader = DataLoader(ev_ds, batch_size=max(args.batch_size, 64),
                           shuffle=False, collate_fn=collate)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best = {"pr_auc": -1.0}
    best_state, since = None, 0

    if verbose:
        print(f"\n  {'ep':>3} {'train loss':>11} {'PR-AUC':>8} {'F1@0.5':>8} "
              f"{'bestF1':>8} {'thr':>5} {'sec':>6}")
        print("  " + "-" * 56)

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tot = nb = 0
        for ids, pad, aux, y, _ in tr_loader:
            opt.zero_grad()
            loss = lossf(model(ids.to(device), pad.to(device), aux.to(device)),
                         y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item(); nb += 1
        sched.step()

        y, scores = predict(model, ev_loader, device)
        m = evaluate(y, [1 if s >= 0.5 else 0 for s in scores], scores)
        bf1, bthr = sweep_threshold(y, scores)
        auc = m["pr_auc"] if m["pr_auc"] is not None else bf1

        if verbose:
            print(f"  {ep:>3} {tot/max(nb,1):>11.4f} {auc:>8.4f} {m['f1']:>8.4f} "
                  f"{bf1:>8.4f} {bthr:>5.2f} {time.time()-t0:>6.1f}")

        if auc > best["pr_auc"]:
            mm = evaluate(y, [1 if s >= bthr else 0 for s in scores], scores)
            best = {"seed": seed, "epoch": ep, "pr_auc": auc, "f1": bf1,
                    "threshold": bthr, "precision": mm["precision"],
                    "recall": mm["recall"], "tp": mm["tp"], "fp": mm["fp"],
                    "fn": mm["fn"], "positives": mm["positives"]}
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            since = 0
        else:
            since += 1
            if since >= args.patience:
                if verbose:
                    print(f"\n  early stop: no PR-AUC improvement for "
                          f"{args.patience} epochs")
                break
    return best, best_state, model.n_params()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="data/bgl5_splits")
    ap.add_argument("--eval", default="val", choices=["val", "test"])
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--d-model", type=int, default=32)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--unk-strategy", default="unk", choices=["unk", "drop"])
    ap.add_argument("--no-aux", action="store_true",
                    help="drop the length/novelty/distinct features. On BGL "
                         "these caused shortcut learning in larger models.")
    ap.add_argument("--overfit", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=1,
                    help="number of seeds to run. Use >=5 for anything you "
                         "intend to report.")
    ap.add_argument("--seed", type=int, default=0, help="first seed")
    ap.add_argument("--fixed-threshold", type=float, default=None,
                    help="use this threshold instead of tuning. REQUIRED for "
                         "an honest --eval test run: pick it on val first.")
    ap.add_argument("--out", default="models")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr_path = os.path.join(args.splits, "train.csv")
    ev_path = os.path.join(args.splits, f"{args.eval}.csv")
    for p in (tr_path, ev_path):
        if not os.path.exists(p):
            print(f"ERROR: {p} not found -- run make_split.py first.", file=sys.stderr)
            return 1

    tr_rows, ev_rows = load_rows(tr_path), load_rows(ev_path)
    vocab = Vocab(r["sequence"] for r in tr_rows)
    use_aux = not args.no_aux
    tr_ds = LogWindowDataset(tr_rows, vocab, args.max_len, args.unk_strategy, use_aux)
    ev_ds = LogWindowDataset(ev_rows, vocab, args.max_len, args.unk_strategy, use_aux)

    print("=" * 74)
    print(f"DATA   vocab {len(vocab)} (built from train only)   device {device}")
    describe("train", tr_ds, vocab)
    describe(args.eval, ev_ds, vocab)
    ev_unk = sum(1 for s in ev_ds.samples if s[1][1].item() > 0)
    print(f"  {args.eval} windows with an unseen template: {ev_unk:,} "
          f"({100*ev_unk/max(len(ev_ds),1):.1f}%)   strategy: {args.unk_strategy}")
    print(f"  auxiliary features: {'ON' if use_aux else 'OFF'}")
    if args.eval == "test":
        print("\n  *** SCORING ON TEST -- this should happen once, at the end ***")
        if args.fixed_threshold is None:
            print("  !! No --fixed-threshold given. Tuning a threshold on test and")
            print("     reporting on test is not a held-out result. Pick the")
            print("     threshold on val, then pass it here.")

    if args.overfit:
        return overfit_check(args, tr_ds, vocab, device)

    tag = (f"d{args.d_model}_l{args.layers}_len{args.max_len}"
           f"{'_noaux' if args.no_aux else ''}_{args.unk_strategy}")
    os.makedirs(args.out, exist_ok=True)

    runs, best_overall, best_state, n_params = [], None, None, 0
    for i in range(args.seeds):
        seed = args.seed + i
        if args.seeds > 1:
            print(f"\n{'='*74}\nSEED {seed}  ({i+1} of {args.seeds})\n{'='*74}")
        r, state, n_params = train_one(args, seed, tr_ds, ev_ds, vocab, device,
                                       verbose=(args.seeds <= 3))
        if args.seeds > 3:
            print(f"  seed {seed}: PR-AUC {r['pr_auc']:.4f}  F1 {r['f1']:.4f}  "
                  f"(epoch {r['epoch']}, thr {r['threshold']:.2f})")
        runs.append(r)
        if best_overall is None or r["pr_auc"] > best_overall["pr_auc"]:
            best_overall, best_state = r, state

    torch.save({"model": best_state, "vocab_itos": vocab.itos,
                "args": vars(args), **best_overall},
               os.path.join(args.out, f"{tag}.pt"))

    # ---------------- summary --------------------------------------------
    aucs = [r["pr_auc"] for r in runs]
    f1s = [r["f1"] for r in runs]
    sd = (lambda v: statistics.stdev(v) if len(v) > 1 else 0.0)

    print("\n" + "=" * 74)
    print(f"RESULT  {tag}   {n_params:,} parameters   {args.seeds} seed(s)")
    print("=" * 74)
    print(f"  PR-AUC   {statistics.mean(aucs):.4f} +/- {sd(aucs):.4f}"
          f"   (min {min(aucs):.4f}, max {max(aucs):.4f})")
    print(f"  F1       {statistics.mean(f1s):.4f} +/- {sd(f1s):.4f}"
          f"   (min {min(f1s):.4f}, max {max(f1s):.4f})")
    b = best_overall
    print(f"\n  best seed {b['seed']} (epoch {b['epoch']}, threshold {b['threshold']:.2f}):"
          f"  precision {b['precision']:.4f}  recall {b['recall']:.4f}")
    print(f"    caught {b['tp']} of {b['positives']} anomalies, "
          f"{b['fp']} false alarms, {b['fn']} missed")

    if args.eval == "val" and args.fixed_threshold is None:
        print("\n  NOTE: the threshold was tuned on val and F1 is reported on val.")
        print("  That is optimistic. PR-AUC is the honest val metric; the honest")
        print("  F1 comes from one final --eval test run with the threshold fixed.")

    print(f"\n  AGAINST THE BASELINES (BGL 5-min windows, val)")
    if "bgl5" not in args.splits:
        print(f"    !! these baselines are for BGL 5-min windows; --splits is")
        print(f"       '{args.splits}', so they may not apply.")
    m_auc, m_f1 = statistics.mean(aucs), statistics.mean(f1s)
    spread = sd(f1s)
    for name, bf1, bauc in BASELINES:
        d = m_f1 - bf1
        tail = ""
        if bauc is not None:
            tail = f"   PR-AUC {bauc:.4f} -> {m_auc - bauc:+.4f}"
        flag = ""
        if args.seeds > 1 and abs(d) < spread:
            flag = "   (within seed spread -- not a real difference)"
        print(f"    {name:<24} F1 {bf1:.4f} -> {d:+.4f}{tail}{flag}")

    if m_f1 > 0.90:
        print("\n  !! Above 0.90 F1. Published work on time-windowed BGL reports")
        print("     ~0.68. Treat as a bug report: re-check the split, the")
        print("     windowing, and that no evaluation data reached the vocab.")
    if args.seeds == 1:
        print("\n  Only one seed. Re-run with --seeds 5 before reporting this.")

    with open(os.path.join(args.out, f"{tag}_metrics.json"), "w") as f:
        json.dump({"tag": tag, "n_params": n_params, "eval_split": args.eval,
                   "seeds": args.seeds, "runs": runs,
                   "pr_auc_mean": m_auc, "pr_auc_sd": sd(aucs),
                   "f1_mean": m_f1, "f1_sd": spread}, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())

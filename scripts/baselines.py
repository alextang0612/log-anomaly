#!/usr/bin/env python3
"""
The baselines your model has to beat. All scored by the same harness on the
same chronological split, on whichever dataset you point it at.

  1. LENGTH ONLY      one threshold AND one direction, both fit on train
  2a. NAIVE KEYWORD   flag any template containing 'error'/'exception'
  2b. RULES           marker templates derived from train
  2c. RULES v2        markers + length, i.e. what the frontier prompt was told
  3. TF-IDF + LR      bag of templates with logistic regression

WHY THE DIRECTION OF THE LENGTH RULE IS FITTED, NOT ASSUMED
-----------------------------------------------------------
On HDFS, anomalies are SHORT: no normal block has fewer than 13 events, while a
quarter of anomalies have 4 or fewer. A truncated lifecycle means a broken block.

On BGL, anomalies are LONG: median 186 events against 16 for normal windows,
because a failure produces a burst of messages.

An earlier version hardcoded "flag short" from the HDFS finding. Run on BGL it
searched the wrong direction entirely and settled on "flag length < 84744",
which flags everything -- precision 0.1074, recall 1.0000, a baseline that had
simply learned to say yes. Both the threshold and the direction are now fit on
train.

WHY MARKER TEMPLATES ARE DERIVED, NOT HARDCODED
-----------------------------------------------
Template IDs are meaningless across datasets, and hand-picking them from an EDA
run over the WHOLE dataset leaks evaluation data into the baseline. Markers are
now derived from the training split only: templates that appear in at least
MIN_ANOM_RATE of anomalous training sequences and at most MAX_NORM_RATE of
normal ones.

Pass --rules hdfs to use the original hand-picked HDFS set instead, which
reproduces the numbers published in docs/week2-findings.md.

Usage:
    python scripts/baselines.py                                   # HDFS
    python scripts/baselines.py --splits data/bgl_splits \\
        --templates data/bgl_processed/templates.csv              # BGL
    python scripts/baselines.py --eval test                       # once, at the end
    python scripts/baselines.py --ngram 2                         # order vs presence
"""

import argparse
import csv
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import report, table  # noqa: E402

csv.field_size_limit(100_000_000)

# Derivation thresholds for marker templates (applied to TRAIN only).
MIN_ANOM_RATE = 0.05    # must appear in >= 5% of anomalous training sequences
MAX_NORM_RATE = 0.01    # must appear in <= 1% of normal ones
MAX_MARKERS = 25

# The original hand-picked HDFS set, kept so published numbers reproduce.
HDFS_RULE_TEMPLATES = {25, 14, 26, 19, 11}
# HDFS lifecycle template IDs, used only by --rules hdfs.
HDFS_T_RECEIVED, HDFS_T_ADDSTORED = 4, 5
HDFS_T_DELETING, HDFS_T_NS_DELETE = 16, 24


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    y = [1 if r["label"] == "Anomaly" else 0 for r in rows]
    seqs = [r["sequence"] for r in rows]
    lens = [int(r["length"]) for r in rows]
    return rows, y, seqs, lens


def f1_of(y, pred):
    tp = sum(1 for t, p in zip(y, pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y, pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y, pred) if t == 1 and p == 0)
    if tp == 0:
        return 0.0
    pr, rc = tp / (tp + fp), tp / (tp + fn)
    return 2 * pr * rc / (pr + rc)


# ---------------------------------------------------------------- baseline 1
def fit_length_rule(y, lens):
    """Return (threshold, direction) maximising F1 on TRAIN.

    direction 'lt' flags len < threshold, 'gt' flags len > threshold.
    Candidate thresholds are the observed lengths, so the search is exact
    rather than a grid guess.
    """
    cands = sorted(set(lens))
    if len(cands) > 2000:                     # keep it quick on wide ranges
        step = len(cands) // 2000
        cands = cands[::step]
    best = (0.0, cands[0] if cands else 0, "lt")
    for thr in cands:
        for direction in ("lt", "gt"):
            pred = length_predict(lens, thr, direction)
            f = f1_of(y, pred)
            if f > best[0]:
                best = (f, thr, direction)
    return best[1], best[2]


def length_predict(lens, thr, direction):
    if direction == "lt":
        return [1 if L < thr else 0 for L in lens]
    return [1 if L > thr else 0 for L in lens]


# --------------------------------------------------------------- baseline 2b
def derive_rule_templates(y, seqs):
    """Marker templates, derived from TRAIN only.

    A template qualifies if it is common enough among anomalies to be useful
    and rare enough among normals to be precise.
    """
    n_anom = sum(y) or 1
    n_norm = (len(y) - sum(y)) or 1
    pa, pn = defaultdict(int), defaultdict(int)
    for lab, s in zip(y, seqs):
        for t in set(s.split()):
            if lab:
                pa[t] += 1
            else:
                pn[t] += 1
    scored = []
    for t in set(pa) | set(pn):
        ra, rn = pa[t] / n_anom, pn[t] / n_norm
        if ra >= MIN_ANOM_RATE and rn <= MAX_NORM_RATE:
            scored.append((ra - rn, int(t), ra, rn))
    scored.sort(key=lambda r: -r[0])
    return [(t, ra, rn) for _, t, ra, rn in scored[:MAX_MARKERS]]


def rules_predict(seqs, templates):
    out = []
    for s in seqs:
        ids = {int(x) for x in s.split()} if s else set()
        out.append(1 if ids & templates else 0)
    return out


def naive_keyword_predict(seqs, tmpl_text):
    bad = {t for t, txt in tmpl_text.items()
           if "exception" in txt.lower() or "error" in txt.lower()}
    return rules_predict(seqs, bad), bad


# --------------------------------------------------------------- baseline 2c
def rules_v2_predict(seqs, lens, templates, thr, direction, hdfs_lifecycle=False):
    """Markers + the fitted length rule, i.e. the signal set the frontier
    prompt was given. With hdfs_lifecycle, also the HDFS-specific checks
    (never completed; re-registered after deletion)."""
    out = []
    for s, L in zip(seqs, lens):
        seq = [int(x) for x in s.split()] if s else []
        ids = set(seq)

        if ids & templates:
            out.append(1); continue
        if (L < thr) if direction == "lt" else (L > thr):
            out.append(1); continue

        if hdfs_lifecycle:
            if not (ids & {HDFS_T_RECEIVED, HDFS_T_ADDSTORED}):
                out.append(1); continue
            first_del = next((i for i, t in enumerate(seq)
                              if t in (HDFS_T_NS_DELETE, HDFS_T_DELETING)), None)
            if first_del is not None and HDFS_T_ADDSTORED in seq[first_del:]:
                out.append(1); continue

        out.append(0)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--templates", default="data/processed/templates.csv")
    ap.add_argument("--eval", default="val", choices=["val", "test"])
    ap.add_argument("--ngram", type=int, default=1)
    ap.add_argument("--rules", default="auto", choices=["auto", "hdfs"],
                    help="auto = derive markers from train (works on any "
                         "dataset). hdfs = the original hand-picked set, which "
                         "reproduces docs/week2-findings.md.")
    args = ap.parse_args()

    tr_path = os.path.join(args.splits, "train.csv")
    ev_path = os.path.join(args.splits, f"{args.eval}.csv")
    for p in (tr_path, ev_path):
        if not os.path.exists(p):
            print(f"ERROR: {p} not found -- run make_split.py first.", file=sys.stderr)
            return 1

    tmpl_text = {}
    if os.path.exists(args.templates):
        with open(args.templates, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                tmpl_text[int(r["template_id"])] = r["template"]

    _, ytr, str_, ltr = load(tr_path)
    _, yev, sev, lev = load(ev_path)

    print("=" * 78)
    print(f"BASELINES   fit on train ({len(ytr):,})   scored on "
          f"{args.eval} ({len(yev):,})")
    print(f"  anomaly rate: train {100*sum(ytr)/max(len(ytr),1):.2f}%  "
          f"{args.eval} {100*sum(yev)/max(len(yev),1):.2f}%")
    if args.eval == "test":
        print("  *** scoring on TEST -- this should happen once, at the end ***")
    print("=" * 78)

    # ---- fitted length rule -------------------------------------------
    thr, direction = fit_length_rule(ytr, ltr)
    arrow = "<" if direction == "lt" else ">"
    print(f"\n  fitted on train: flag length {arrow} {thr:,}")
    print("    (both threshold and DIRECTION are fit -- HDFS anomalies are "
          "short, BGL's are long)")

    # ---- markers -------------------------------------------------------
    if args.rules == "hdfs":
        markers = HDFS_RULE_TEMPLATES
        print(f"\n  marker templates: hand-picked HDFS set {sorted(markers)}")
    else:
        derived = derive_rule_templates(ytr, str_)
        markers = {t for t, _, _ in derived}
        print(f"\n  marker templates derived from train "
              f"(>={100*MIN_ANOM_RATE:.0f}% of anomalies, "
              f"<={100*MAX_NORM_RATE:.0f}% of normals): {len(markers)} found")
        for t, ra, rn in derived[:8]:
            print(f"    [{t:>4}] {100*ra:5.1f}% anom / {100*rn:5.2f}% norm   "
                  f"{tmpl_text.get(t, '?')[:52]}")
        if len(derived) > 8:
            print(f"    ... and {len(derived)-8} more")
        if not markers:
            print("    !! none qualified -- no single template separates the "
                  "classes.\n       That itself is a finding: the signal is in "
                  "combinations.")

    results = []

    results.append((f"Length only (len {arrow} {thr:,})",
                    report(f"1. LENGTH ONLY  (flag length {arrow} {thr:,}, fit on train)",
                           yev, length_predict(lev, thr, direction),
                           notes="no model, no features, one threshold and one "
                                 "direction")))

    if tmpl_text:
        naive_pred, bad = naive_keyword_predict(sev, tmpl_text)
        results.append(("Naive keyword (error|exception)",
                        report("2a. NAIVE KEYWORD RULE  (any template containing "
                               "'error'/'exception')",
                               yev, naive_pred,
                               notes=f"{len(bad)} templates matched; the "
                                     "intuitive rule, built on vocabulary "
                                     "rather than evidence")))

    results.append((f"Rules ({args.rules}-derived markers)",
                    report(f"2b. MARKER TEMPLATES  ({len(markers)} templates, "
                           f"{args.rules})",
                           yev, rules_predict(sev, markers),
                           notes="presence of any high-precision marker")))

    results.append(("Rules v2 (markers + length)",
                    report("2c. RULES v2  (markers + fitted length"
                           + (" + HDFS lifecycle)" if args.rules == "hdfs" else ")"),
                           yev, rules_v2_predict(sev, lev, markers, thr, direction,
                                                 hdfs_lifecycle=(args.rules == "hdfs")),
                           notes="the signal set the frontier prompt was given "
                                 "-- the fair comparison")))

    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
    except ImportError:
        print("\n  SKIPPED TF-IDF + LR: uv pip install scikit-learn", file=sys.stderr)
        table(results)
        return 0

    vec = TfidfVectorizer(analyzer="word", token_pattern=r"\S+",
                          ngram_range=(1, args.ngram))
    Xtr = vec.fit_transform(str_)
    Xev = vec.transform(sev)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(Xtr, ytr)
    score = clf.predict_proba(Xev)[:, 1]

    label = "TF-IDF + LR" + (f" ({args.ngram}-gram)" if args.ngram > 1 else " (bag)")
    results.append((label,
                    report(f"3. {label.upper()}  [{Xtr.shape[1]} features, "
                           "class_weight=balanced]",
                           yev, clf.predict(Xev), score,
                           notes="this is the real bar")))

    table(results)

    print("  Record the best F1 above. That number is what week 9 has to beat.")
    if args.ngram == 1:
        print("  Next: rerun with --ngram 2. If bigrams barely help, ORDER adds")
        print("  little over PRESENCE on this data -- which sharpens exactly what")
        print("  your sequence model has to justify.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

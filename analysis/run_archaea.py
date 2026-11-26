#!/usr/bin/env python
"""
Archaeal cross-domain test with a window-offset scan.
Run from the REPOSITORY ROOT (the .pkl models are read from the current directory):
  python analysis/run_archaea.py
Optional: --pos FILE_OR_URL --neg FILE_OR_URL

Data: Sganzerla Martinez et al. (2022) archaeal promoters, downloaded at run time from a pinned commit
(github.com/gustavsganzerla/archaeal_promoters). The dataset repository has no licence file, so it is
not redistributed here. Negatives are the dataset's shuffled sequences (equal GC to the promoters).
Offset 0 reproduces the paper (3,753 + 3,741 sequences, acc 0.535, AUC 0.556, recall 0.557).
The offset scan is a diagnostic only: do not report the best offset as model performance.
"""
import argparse, collections
import numpy as np
from sklearn.metrics import roc_auc_score
from common import load_pickle, build_matrix, combine

COMMIT = "fb22b87255d0d4c2cc0c90436f71f21db79377f1"   # dataset commit of 2022-12-27
BASE = f"https://raw.githubusercontent.com/gustavsganzerla/archaeal_promoters/{COMMIT}/"
ap = argparse.ArgumentParser()
ap.add_argument("--pos", default=BASE + "all_promoters_v2.txt")
ap.add_argument("--neg", default=BASE + "all_shuffled_v2.txt")
ap.add_argument("--max-offset", type=int, default=40)
args = ap.parse_args()


def read(src):
    if src.startswith("http"):
        import requests
        r = requests.get(src, timeout=60)
        r.raise_for_status()
        text = r.text
    else:
        text = open(src).read()
    return [l.strip().upper() for l in text.strip().split("\n")
            if len(l.strip()) >= 81 and set(l.strip().upper()) <= set("ACGT")]

pos, neg = read(args.pos), read(args.neg)
gc = lambda ss: float(np.mean([(s.count("G") + s.count("C")) / len(s) for s in ss]))
print(f"promoters {len(pos)}, controls {len(neg)}")
print("length counts promoters:", collections.Counter(len(s) for s in pos).most_common(4))
print("length counts controls :", collections.Counter(len(s) for s in neg).most_common(4))
print(f"mean GC promoters {gc(pos):.3f} | controls {gc(neg):.3f}  (equal values suggest composition-preserving shuffles)")

import os
assert os.path.exists("feature_names.pkl"), "Run from the repository root (feature_names.pkl not found)"
m1 = load_pickle("stage1_xgb.pkl"); m2 = load_pickle("stage2_xgb.pkl")
top = np.asarray(load_pickle("top_idx.pkl"))
if top.dtype.kind in "US":
    names = list(load_pickle("feature_names.pkl")); top = np.array([names.index(t) for t in top])

Lmax = min(len(s) for s in pos + neg)
print(f"\nshortest sequence {Lmax} bp. Scanning window start offsets 0..{min(args.max_offset, Lmax - 81)} (offset 0 = first 81 bases, the original analysis)")
print("start | Stage1 acc  AUC   promoter-recall  control-FPR | two-stage acc")
y = np.array([1] * len(pos) + [0] * len(neg))
best = None
for start in range(0, min(args.max_offset, Lmax - 81) + 1):
    wins = [s[start:start + 81] for s in pos + neg]
    X = build_matrix(wins, "feature_names.pkl").to_numpy()
    p1 = m1.predict_proba(X)[:, 1]
    p2 = m2.predict_proba(X[:, top])[:, 1]
    pf, _ = combine(p1, p2)
    acc, auc = ((p1 >= .5) == y).mean(), roc_auc_score(y, p1)
    rec, fpr = (p1[y == 1] >= .5).mean(), (p1[y == 0] >= .5).mean()
    acc2 = ((pf >= .5) == y).mean()
    print(f"{start:5d} | {acc:.3f}     {auc:.3f}  {rec:.3f}            {fpr:.3f}        | {acc2:.3f}")
    if best is None or auc > best[1]:
        best = (start, auc, acc)
print("(diagnostic scan only: best-of-N offsets is selected on the test data)")
print(f"\nbest AUC at start offset {best[0]} (AUC {best[1]:.3f}, accuracy {best[2]:.3f})")

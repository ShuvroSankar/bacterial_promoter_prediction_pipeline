#!/usr/bin/env python
"""
Run the SAVED HybProm models on RegulonDB promoters (positives only) + shuffled controls,
and test sensitivity to window misalignment (reviewer point 4).

  python run_regulondb.py --seqs regulondb.fa
  python run_regulondb.py --seqs regulondb_long.tsv --seq-col sequence --tss-index 200   # raw seqs longer than 81bp
"""
import argparse, json
import numpy as np
from common import read_sequences, standardise, build_matrix, load_pickle, combine

ap = argparse.ArgumentParser()
ap.add_argument("--seqs", required=True); ap.add_argument("--seq-col")
ap.add_argument("--tss-index", type=int, help="0-based index of the +1 base inside each raw sequence (enables window-shift scan)")
ap.add_argument("--stage1", default="stage1_xgb.pkl"); ap.add_argument("--stage2", default="stage2_xgb.pkl")
ap.add_argument("--top-idx", default="top_idx.pkl"); ap.add_argument("--feature-names", default="feature_names.pkl")
ap.add_argument("--shifts", type=int, nargs="*", default=[-10, -5, -3, -1, 0, 1, 3, 5, 10])
ap.add_argument("--out", default="regulondb_results.json")
args = ap.parse_args()

m1 = load_pickle(args.stage1); m2 = load_pickle(args.stage2)
top = np.asarray(load_pickle(args.top_idx))
if top.dtype.kind in "US":
    names = list(load_pickle(args.feature_names)); top = np.array([names.index(t) for t in top])
raw = read_sequences(args.seqs, args.seq_col)
rng = np.random.default_rng(0)


def evaluate(seqs):
    X = build_matrix(seqs, args.feature_names).to_numpy()
    p1 = m1.predict_proba(X)[:, 1]
    p2 = m2.predict_proba(X[:, top])[:, 1]
    pf, _ = combine(p1, p2)
    return p1, pf


def window(s, shift=0):
    if args.tss_index is not None:
        a = args.tss_index - 80 + shift
        if a < 0 or a + 81 > len(s):
            return None
        return standardise(s[a:a + 81])
    return standardise(s)


base = [w for w in (window(s) for s in raw) if w]
p1, pf = evaluate(base)
out = dict(n=len(base), stage1_recall=float((p1 >= .5).mean()), two_stage_recall=float((pf >= .5).mean()),
           mean_prob_stage1=float(p1.mean()))
print(f"n={len(base)}  Stage1 recall={out['stage1_recall']:.3f}  two-stage recall={out['two_stage_recall']:.3f}  mean p={p1.mean():.3f}")
print("(Baseline CDBProm on same set in the paper: recall 0.181, mean p 0.31)")

shuf = ["".join(rng.permutation(list(s))) for s in base]
q1, qf = evaluate(shuf)
out["shuffled_control_positive_rate_stage1"] = float((q1 >= .5).mean())
out["shuffled_control_positive_rate_two_stage"] = float((qf >= .5).mean())
print(f"Mononucleotide-shuffled controls predicted 'promoter': Stage1 {out['shuffled_control_positive_rate_stage1']:.3f}, "
      f"two-stage {out['shuffled_control_positive_rate_two_stage']:.3f}  (composition-matched false-positive rate)")

if args.tss_index is not None:
    out["shift_scan"] = {}
    for sft in args.shifts:
        ws = [w for w in (window(s, sft) for s in raw) if w]
        if not ws:
            continue
        a, b = evaluate(ws)
        out["shift_scan"][sft] = dict(n=len(ws), stage1_recall=float((a >= .5).mean()), two_stage_recall=float((b >= .5).mean()))
        print(f"shift {sft:+3d}: n={len(ws)} Stage1 recall={(a>=.5).mean():.3f} two-stage={(b>=.5).mean():.3f}")
    print("Recall dropping sharply for small shifts = window alignment matters (supports the reviewer's mismatch explanation).")
json.dump(out, open(args.out, "w"), indent=2)

#!/usr/bin/env python
"""
HybProm ablation + Stage-2 significance + nested-CV leakage check.

Addresses reviewer points 2, 3, 5 and the redundancy check:
  A. Same-split feature ablation (DDS-only vs k-mer-only vs hybrid ...)
  B. Stage 1 vs two-stage: McNemar + paired bootstrap on the held-out test set
  C. Leak-free nested CV (SHAP selection inside each fold) vs leaky CV
  D. Real composition of the top-30 SHAP features (vs top_idx.pkl if present)
  E. Optional train/test near-duplicate check (--redundancy)

Usage (from the repo root, after pasting your extractor into features.py):
  python hybprom_ablation.py --pos Data_1/positives.fa --neg Data_1/negatives.fa
  python hybprom_ablation.py --table Data_1/all.tsv --seq-col sequence --label-col label
"""
import argparse, json, os, time
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import roc_auc_score
from common import (read_sequences, read_table, standardise, build_matrix, group_of, make_stage1,
                    make_stage2, shap_importance, combine, metrics, load_pickle)

ap = argparse.ArgumentParser()
ap.add_argument("--pos"); ap.add_argument("--neg")
ap.add_argument("--table"); ap.add_argument("--seq-col", default="sequence"); ap.add_argument("--label-col", default="label")
ap.add_argument("--seed", type=int, default=42, help="Use the SAME seed as your notebook's train_test_split")
ap.add_argument("--repeats", type=int, default=5)
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--feature-names", default="feature_names.pkl")
ap.add_argument("--top-idx", default="top_idx.pkl")
ap.add_argument("--redundancy", action="store_true")
ap.add_argument("--dedup", action="store_true", help="drop exact duplicate sequences before splitting")
ap.add_argument("--out", default="ablation_out")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
rng = np.random.default_rng(args.seed)
R = {}  # everything that goes into the JSON


def log(*a):
    print(*a, flush=True)


# ---------------- data ----------------
if args.table:
    seqs_raw, y_raw = read_table(args.table, args.seq_col, args.label_col)
else:
    pos = read_sequences(args.pos); neg = read_sequences(args.neg)
    seqs_raw = pos + neg; y_raw = np.array([1] * len(pos) + [0] * len(neg))
seqs, y = [], []
dropped = 0
for s, l in zip(seqs_raw, y_raw):
    t = standardise(s)
    if t is None:
        dropped += 1; continue
    seqs.append(t); y.append(int(l))
y = np.array(y)
if args.dedup:
    seen, keep = set(), []
    for i, s in enumerate(seqs):
        if s not in seen:
            seen.add(s); keep.append(i)
    log(f"dedup: removed {len(seqs)-len(keep)} exact duplicates")
    seqs = [seqs[i] for i in keep]; y = y[keep]
dups = len(seqs) - len(set(seqs))
log(f"Loaded {len(seqs)} sequences (dropped {dropped} non-ACGT); pos={int(y.sum())} neg={int((1-y).sum())}; exact duplicates={dups}")
R["data"] = dict(n=len(seqs), pos=int(y.sum()), neg=int((1 - y).sum()), dropped=dropped, exact_duplicates=dups)

t0 = time.time()
X = build_matrix(seqs, args.feature_names)
cols = list(X.columns)
G = {c: group_of(c) for c in cols}
gcount = Counter(G.values())
log(f"Feature matrix {X.shape} built in {time.time()-t0:.0f}s. Groups: {dict(gcount)}  (paper: basic4, motif2, k2 16, k3 64, dds_summary 5, dds_pos 80)")
const = [c for c in cols if X[c].nunique() <= 1]
log(f"Constant (zero-variance) features: {const}")
R["groups"] = dict(gcount); R["constant_features"] = const
Xv = X.to_numpy()
ix = {c: i for i, c in enumerate(cols)}


def cols_of(*gs):
    return [c for c in cols if G[c] in gs]


SETS = {
    "GC content only": ["gc_content"],
    "Basic stats": cols_of("basic"),
    "DDS only (pos+summary, CDBProm-like)": cols_of("dds_pos", "dds_summary"),
    "DDS positional only": cols_of("dds_pos"),
    "k-mer only (k2+k3)": cols_of("k2", "k3"),
    "No DDS (basic+motif+k2+k3)": cols_of("basic", "motif", "k2", "k3"),
    "Hybrid full": cols,
    "Hybrid minus constant features": [c for c in cols if c not in const],
    "Hybrid minus GC/AT": [c for c in cols if c not in ("gc_content", "at_content")],
}
SETS = {k: v for k, v in SETS.items() if v}


def fit_proba(cset, tr, te, seed):
    m = make_stage1(seed)
    idx = [ix[c] for c in cset]
    m.fit(Xv[tr][:, idx], y[tr])
    return m.predict_proba(Xv[te][:, idx])[:, 1], m


# ---------------- A. ablation ----------------
log("\n=== A. Feature-set ablation (identical split, Stage-1 hyperparameters) ===")
all_idx = np.arange(len(y))
tr, te = train_test_split(all_idx, test_size=0.2, stratify=y, random_state=args.seed)
prim = {}; P = {}
for name, cset in SETS.items():
    p, _ = fit_proba(cset, tr, te, args.seed)
    P[name] = p; prim[name] = metrics(y[te], p); prim[name]["n_features"] = len(cset)
rep = defaultdict(lambda: defaultdict(list))
for r in range(args.repeats):
    s = args.seed + 1 + r
    tr_r, te_r = train_test_split(all_idx, test_size=0.2, stratify=y, random_state=s)
    for name, cset in SETS.items():
        p, _ = fit_proba(cset, tr_r, te_r, s)
        m = metrics(y[te_r], p)
        rep[name]["acc"].append(m["acc"]); rep[name]["auc"].append(m["auc"])
rows = []
for name in SETS:
    m = prim[name]
    rows.append({"Feature set": name, "#feat": m["n_features"], "Test acc": m["acc"], "Test AUC": m["auc"],
                 "Recall": m["recall"], "FPR": m["fpr"],
                 f"Acc mean±sd ({args.repeats} splits)": f"{np.mean(rep[name]['acc']):.3f}±{np.std(rep[name]['acc']):.3f}",
                 f"AUC mean±sd ({args.repeats} splits)": f"{np.mean(rep[name]['auc']):.3f}±{np.std(rep[name]['auc']):.3f}"})
tab = pd.DataFrame(rows)
log(tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
tab.to_csv(f"{args.out}/ablation_table.csv", index=False)
R["ablation_primary"] = prim
R["ablation_repeats"] = {k: {m: (float(np.mean(v)), float(np.std(v))) for m, v in d.items()} for k, d in rep.items()}
hyb = prim["Hybrid full"]
log(f"\nSANITY: Hybrid full test acc = {hyb['acc']:.3f}, AUC = {hyb['auc']:.3f}  (paper Stage 1: 0.814 / 0.895). "
    "If far off, your split seed or preprocessing differs from the notebook.")


def mcnemar(ya, pa, pb, thr=0.5):
    ca = ((pa >= thr).astype(int) == ya); cb = ((pb >= thr).astype(int) == ya)
    b = int((ca & ~cb).sum()); c = int((~ca & cb).sum())
    pv = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    return b, c, pv


def boot_delta(ya, pa, pb, B=args.boot, thr=0.5):
    n = len(ya)
    ca = ((pa >= thr).astype(int) == ya).astype(float); cb = ((pb >= thr).astype(int) == ya).astype(float)
    idx = rng.integers(0, n, (B, n))
    dacc = cb[idx].mean(1) - ca[idx].mean(1)
    dauc = np.empty(B)
    for i in range(B):
        j = idx[i]
        if len(set(ya[j])) < 2:
            dauc[i] = np.nan; continue
        dauc[i] = roc_auc_score(ya[j], pb[j]) - roc_auc_score(ya[j], pa[j])
    q = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    return dict(dacc=float(cb.mean() - ca.mean()), dacc_ci=q(dacc),
                dauc=float(roc_auc_score(ya, pb) - roc_auc_score(ya, pa)), dauc_ci=q(dauc))


log("\n--- Paired comparisons on the primary test split (B vs Hybrid full; positive delta = Hybrid better) ---")
R["paired_vs_hybrid"] = {}
yt = y[te]
for name in SETS:
    if name == "Hybrid full":
        continue
    b, c, pv = mcnemar(yt, P[name], P["Hybrid full"])
    bd = boot_delta(yt, P[name], P["Hybrid full"])
    wins = int(sum(h > o for h, o in zip(rep["Hybrid full"]["acc"], rep[name]["acc"])))
    R["paired_vs_hybrid"][name] = dict(only_other_correct=b, only_hybrid_correct=c, mcnemar_p=pv, **bd, repeat_wins=wins)
    log(f"{name:42s} dAcc={bd['dacc']:+.3f} [{bd['dacc_ci'][0]:+.3f},{bd['dacc_ci'][1]:+.3f}]  "
        f"dAUC={bd['dauc']:+.3f} [{bd['dauc_ci'][0]:+.3f},{bd['dauc'][1] if False else bd['dauc_ci'][1]:+.3f}]  "
        f"McNemar p={pv:.3g}  hybrid wins {wins}/{args.repeats} repeat splits")

# ---------------- B/D. Stage 2 on held-out test ----------------
log("\n=== B. Stage 1 vs two-stage on the primary held-out test set ===")
m1 = make_stage1(args.seed); m1.fit(Xv[tr], y[tr])
p1 = m1.predict_proba(Xv[te])[:, 1]
imp = shap_importance(m1, Xv[tr])
order = np.argsort(-imp)
top30 = order[:30]
m2 = make_stage2(args.seed); m2.fit(Xv[tr][:, top30], y[tr])
p2 = m2.predict_proba(Xv[te][:, top30])[:, 1]
pf, band = combine(p1, p2)
s1m, tsm = metrics(yt, p1), metrics(yt, pf)
b, c, pv = mcnemar(yt, p1, pf); bd = boot_delta(yt, p1, pf)
log(f"Stage 1   : acc={s1m['acc']:.4f} AUC={s1m['auc']:.4f} FP={s1m['fp']} FN={s1m['fn']}")
log(f"Two-stage : acc={tsm['acc']:.4f} AUC={tsm['auc']:.4f} FP={tsm['fp']} FN={tsm['fn']}")
log(f"McNemar: only-Stage1-correct={b}, only-two-stage-correct={c}, exact p={pv:.3g}")
log(f"Paired bootstrap dAcc={bd['dacc']:+.4f} 95% CI [{bd['dacc_ci'][0]:+.4f},{bd['dacc_ci'][1]:+.4f}]; "
    f"dAUC={bd['dauc']:+.4f} [{bd['dauc_ci'][0]:+.4f},{bd['dauc_ci'][1]:+.4f}]")
nb = int(band.sum())
if nb:
    a1 = float(((p1[band] >= .5).astype(int) == yt[band]).mean()); a2 = float(((pf[band] >= .5).astype(int) == yt[band]).mean())
    bb, cc, pvb = mcnemar(yt[band], p1[band], pf[band])
    log(f"Uncertain band [0.3,0.7): n={nb} ({nb/len(yt):.1%}); Stage1 acc={a1:.3f}; two-stage acc={a2:.3f}; "
        f"discordant {bb}/{cc}; McNemar p={pvb:.3g}")
    R["band"] = dict(n=nb, stage1_acc=a1, two_stage_acc=a2, mcnemar_p=pvb)
R["stage2_test"] = dict(stage1=s1m, two_stage=tsm, mcnemar=[b, c, pv], boot=bd)

log("\n=== D. Composition of the top-30 SHAP features (this run) ===")
comp = Counter(G[cols[i]] for i in top30)
log(dict(comp)); log("Top-30:", [cols[i] for i in top30])
log("Top-20:", [cols[i] for i in order[:20]], " <- compare with Fig. 4")
R["top30_composition"] = dict(comp); R["top30"] = [cols[i] for i in top30]
if os.path.exists(args.top_idx):
    ti = list(np.asarray(load_pickle(args.top_idx)).tolist())
    names = [cols[i] if not isinstance(i, str) else i for i in ti]
    log("top_idx.pkl composition (the ACTUAL saved Stage 2 features):", dict(Counter(group_of(n) for n in names)))
    log("top_idx.pkl features:", names)
    R["top_idx_pkl"] = dict(composition=dict(Counter(group_of(n) for n in names)), features=names)

# ---------------- C. nested vs leaky CV ----------------
log("\n=== C. 5-fold CV: SHAP selection nested inside folds vs done once on all data (leaky) ===")
skf = StratifiedKFold(5, shuffle=True, random_state=args.seed)
mfull = make_stage1(args.seed); mfull.fit(Xv, y)
leaky_top = np.argsort(-shap_importance(mfull, Xv))[:30]
res = {k: dict(acc1=[], acc2=[], auc1=[], auc2=[]) for k in ("nested", "leaky")}
oof = {k: dict(y=[], p1=[], pf=[]) for k in ("nested", "leaky")}
for f, (a, bidx) in enumerate(skf.split(Xv, y)):
    s = args.seed + f
    m1f = make_stage1(s); m1f.fit(Xv[a], y[a])
    q1 = m1f.predict_proba(Xv[bidx])[:, 1]
    tops = {"nested": np.argsort(-shap_importance(m1f, Xv[a]))[:30], "leaky": leaky_top}
    for kind, tp in tops.items():
        m2f = make_stage2(s); m2f.fit(Xv[a][:, tp], y[a])
        q2 = m2f.predict_proba(Xv[bidx][:, tp])[:, 1]
        qf, _ = combine(q1, q2)
        r_ = res[kind]
        r_["acc1"].append(metrics(y[bidx], q1)["acc"]); r_["acc2"].append(metrics(y[bidx], qf)["acc"])
        r_["auc1"].append(metrics(y[bidx], q1)["auc"]); r_["auc2"].append(metrics(y[bidx], qf)["auc"])
        oof[kind]["y"].append(y[bidx]); oof[kind]["p1"].append(q1); oof[kind]["pf"].append(qf)
R["cv"] = {}
for kind in ("nested", "leaky"):
    r_ = res[kind]
    yy = np.concatenate(oof[kind]["y"]); a1 = np.concatenate(oof[kind]["p1"]); af = np.concatenate(oof[kind]["pf"])
    b, c, pv = mcnemar(yy, a1, af)
    log(f"[{kind:6s}] Stage1 acc {np.mean(r_['acc1']):.4f}±{np.std(r_['acc1']):.4f} AUC {np.mean(r_['auc1']):.4f}±{np.std(r_['auc1']):.4f} | "
        f"two-stage acc {np.mean(r_['acc2']):.4f}±{np.std(r_['acc2']):.4f} AUC {np.mean(r_['auc2']):.4f}±{np.std(r_['auc2']):.4f} | "
        f"pooled OOF McNemar b={b} c={c} p={pv:.3g}")
    R["cv"][kind] = {k: (float(np.mean(v)), float(np.std(v))) for k, v in r_.items()}
    R["cv"][kind]["mcnemar"] = [b, c, pv]
log("Paper Table III reports Stage 1 82.4±0.8 / two-stage 82.4±0.7 (AUC .901/.902).")

# ---------------- E. redundancy ----------------
if args.redundancy:
    log("\n=== E. Train/test near-duplicate check (shared 12-mers, forward strand) ===")
    K = 12
    kms = lambda s: {s[i:i + K] for i in range(len(s) - K + 1)}
    inv = defaultdict(list)
    for i in tr:
        for k in kms(seqs[i]):
            inv[k].append(i)
    frac = []
    for j in te:
        cnt = Counter()
        for k in kms(seqs[j]):
            cnt.update(inv.get(k, ()))
        frac.append(max(cnt.values()) / (len(seqs[j]) - K + 1) if cnt else 0.0)
    frac = np.array(frac)
    out = {f">={t}": float((frac >= t).mean()) for t in (0.3, 0.5, 0.8, 1.0)}
    log("Fraction of test sequences sharing >= X of their 12-mers with a single training sequence:", out)
    R["redundancy"] = out
    for lab in (0, 1):
        log(f"  class {lab}: >=0.5 -> {(frac[yt==lab]>=0.5).mean():.3f}")

json.dump(R, open(f"{args.out}/ablation_results.json", "w"), indent=2, default=float)
log(f"\nSaved: {args.out}/ablation_table.csv and {args.out}/ablation_results.json  <- send me these two files (small).")

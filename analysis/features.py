"""
HybProm 171-feature extractor -- exact mirror of extract_features_81() in HybProm_clean.ipynb.

  basic 4   : gc_content, at_content, entropy, seq_length
  motif 2   : minus10_score, minus35_score
  k2 16, k3 64
  dds_summary 5 : computed from DDS_TABLE (app table, default 0.5)
  dds_pos 80    : computed from STABILITY_VALUES (CDBProm energies, default -1.3)
"""
import os, pickle
from itertools import product
from math import log2

import numpy as np

STABILITY_VALUES = {
    'AA': -1.0,  'AT': -0.88, 'TA': -0.58, 'AG': -1.3,
    'GA': -1.3,  'TT': -1.0,  'AC': -1.45, 'CA': -1.45,
    'TG': -1.44, 'GT': -1.44, 'TC': -1.28, 'CT': -1.28,
    'CC': -1.84, 'CG': -2.24, 'GC': -2.27, 'GG': -1.84,
}
DDS_TABLE = {
    'AA': 1.0, 'AT': 0.5, 'AG': 0.8, 'AC': 0.9,
    'TA': 0.6, 'TT': 1.0, 'TG': 0.7, 'TC': 0.8,
    'GA': 0.9, 'GT': 0.8, 'GG': 1.0, 'GC': 1.2,
    'CA': 0.8, 'CT': 0.7, 'CG': 1.1, 'CC': 1.0,
}


def gc_content(seq):
    valid = [b for b in seq if b in "ACGT"]
    return (seq.count("G") + seq.count("C")) / len(valid) if valid else 0.0


def shannon_entropy(seq):
    freq = {b: seq.count(b) / len(seq) for b in "ACGT"}
    return -sum(f * log2(f + 1e-9) for f in freq.values())


def motif_score(seq, motif):
    best, L = 0, len(motif)
    for i in range(len(seq) - L + 1):
        m = sum(seq[i + j] == motif[j] for j in range(L)) / L
        best = max(best, m)
    return best


def kmer_freq(seq, k):
    kmers = ["".join(p) for p in product("ACGT", repeat=k)]
    total = max(len(seq) - k + 1, 1)
    return {f"k{k}_{kmer}": seq.count(kmer) / total for kmer in kmers}


def dds_summary(seq):
    vals = [DDS_TABLE.get(seq[i:i + 2], 0.5) for i in range(len(seq) - 1)]
    feats = {
        "dds_mean": np.mean(vals), "dds_std": np.std(vals),
        "dds_min": np.min(vals), "dds_max": np.max(vals),
        "dds_range": np.max(vals) - np.min(vals),
    }
    for i, v in enumerate(vals[:10]):      # overwritten below, as in the notebook
        feats[f"dds_pos{i}"] = v
    return feats


_NAMES = None
if os.path.exists("feature_names.pkl"):
    with open("feature_names.pkl", "rb") as fh:
        _NAMES = list(pickle.load(fh))


def extract_features(seq: str) -> dict:
    seq = seq.upper()[:81]
    while len(seq) < 81:
        seq += seq[-1]
    f = {}
    f["gc_content"] = gc_content(seq)
    f["at_content"] = 1 - f["gc_content"]
    f["entropy"] = shannon_entropy(seq)
    f["seq_length"] = len(seq)
    f["minus10_score"] = motif_score(seq, "TATAAT")
    f["minus35_score"] = motif_score(seq, "TTGACA")
    f.update(kmer_freq(seq, 2))
    f.update(kmer_freq(seq, 3))
    f.update(dds_summary(seq))
    for i in range(80):
        f[f"dds_pos{i}"] = STABILITY_VALUES.get(seq[i:i + 2], -1.3)
    if _NAMES is not None:
        missing = [n for n in _NAMES if n not in f]
        if missing:
            raise KeyError(f"Not produced: {missing[:5]}")
        return {n: f[n] for n in _NAMES}
    return f


if __name__ == "__main__":
    import random
    s = "".join(random.choice("ACGT") for _ in range(81))
    out = extract_features(s)
    print(len(out), "features")
    if _NAMES is not None:
        print("matches feature_names.pkl:", list(out) == _NAMES)

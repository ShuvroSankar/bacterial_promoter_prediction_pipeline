import os, pickle
import numpy as np
import pandas as pd

WINDOW = 81


# ---------- IO ----------
def read_sequences(path, seq_col=None):
    with open(path) as fh:
        text = fh.read()
    _lines = [l for l in text.splitlines() if l.strip() and not l.startswith("#")]
    if _lines and _lines[0].startswith("1)"):          # RegulonDB numbered header
        col = int(seq_col) if seq_col else 5             # pmSequence = 6th column
        return [r[col] for r in (l.split("\t") for l in _lines[1:]) if len(r) > col]
    if text.lstrip().startswith(">"):
        seqs, cur = [], []
        for line in text.splitlines():
            if line.startswith(">"):
                if cur:
                    seqs.append("".join(cur)); cur = []
            else:
                cur.append(line.strip())
        if cur:
            seqs.append("".join(cur))
        return seqs
    first = text.splitlines()[0]
    if "\t" in first or "," in first:
        sep = "\t" if "\t" in first else ","
        df = pd.read_csv(path, sep=sep)
        col = seq_col or next((c for c in df.columns if "seq" in str(c).lower()), df.columns[0])
        return df[col].astype(str).tolist()
    return [l.strip() for l in text.splitlines() if l.strip()]


def read_table(path, seq_col, label_col):
    with open(path) as fh:
        first = fh.readline()
    sep = "\t" if "\t" in first else ","
    df = pd.read_csv(path, sep=sep)
    return df[seq_col].astype(str).tolist(), df[label_col].to_numpy()


def standardise(seq, window=WINDOW):
    """Mirror of the paper's preprocessing: uppercase, ACGT only, trim to first 81,
    pad short sequences with the terminal nucleotide."""
    s = str(seq).strip().upper().replace("U", "T")
    if not s or set(s) - set("ACGT"):
        return None
    if len(s) > window:
        s = s[:window]
    elif len(s) < window:
        s = s + s[-1] * (window - len(s))
    return s


def load_pickle(path):
    try:
        import joblib
        return joblib.load(path)
    except Exception:
        with open(path, "rb") as fh:
            return pickle.load(fh)


# ---------- features ----------
def build_matrix(seqs, feature_names_path=None):
    from features import extract_features
    rows = [extract_features(s) for s in seqs]
    df = pd.DataFrame(rows)
    if feature_names_path and os.path.exists(feature_names_path):
        names = list(load_pickle(feature_names_path))
        missing = [n for n in names if n not in df.columns]
        extra = [n for n in df.columns if n not in names]
        if missing or extra:
            raise ValueError(f"Feature mismatch vs feature_names.pkl. missing={missing[:5]} extra={extra[:5]}")
        df = df[names]
    return df.astype(float)


def group_of(name):
    if name.startswith("dds_pos"):
        return "dds_pos"
    if name.startswith("dds"):
        return "dds_summary"
    if name.startswith("k2_"):
        return "k2"
    if name.startswith("k3_"):
        return "k3"
    if name.startswith("minus"):
        return "motif"
    return "basic"


# ---------- models ----------
def _xgb():
    import xgboost as xgb
    return xgb


def make_stage1(seed):
    return _xgb().XGBClassifier(n_estimators=200, max_depth=7, learning_rate=0.1, subsample=0.8,
                                eval_metric="logloss", random_state=seed, n_jobs=-1, verbosity=0)


def make_stage2(seed):
    # Paper gives only n_estimators=100, max_depth=5. learning_rate/subsample are
    # ASSUMED equal to Stage 1 - change here if your notebook differs.
    return _xgb().XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, subsample=0.8,
                                eval_metric="logloss", random_state=seed, n_jobs=-1, verbosity=0)


def shap_importance(model, X):
    """Mean |SHAP| via XGBoost's built-in exact TreeSHAP (same values TreeExplainer gives)."""
    xgb = _xgb()
    contrib = model.get_booster().predict(xgb.DMatrix(np.asarray(X)), pred_contribs=True)
    return np.abs(contrib[:, :-1]).mean(axis=0)


def combine(p1, p2, lo=0.3, hi=0.7):
    band = (p1 >= lo) & (p1 < hi)
    return np.where(band, (p1 + p2) / 2.0, p1), band


def metrics(y, p, thr=0.5):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y); pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    return dict(acc=(tp + tn) / len(y), auc=float(roc_auc_score(y, p)),
                recall=tp / max(tp + fn, 1), fpr=fp / max(fp + tn, 1),
                precision=tp / max(tp + fp, 1), tp=tp, tn=tn, fp=fp, fn=fn)

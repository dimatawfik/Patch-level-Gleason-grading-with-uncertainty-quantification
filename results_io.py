"""
results_io.py - the ONE shared format for prediction files.

Every method (baseline, MC dropout, deep ensemble) saves its test-set predictions
as a CSV with exactly these columns, one row per patch:

    patch_id, label, pred, p_nc, p_g3, p_g4, p_g5, maxprob, entropy, mi

    patch_id : image file name (from the data loader's `names`)
    label    : true class 0-3 (0=NC, 1=G3, 2=G4, 3=G5)
    pred     : predicted class = argmax of the probabilities
    p_*      : predicted probabilities (for MC dropout / ensemble: the MEAN over
               the T passes / M models); they sum to 1
    maxprob  : max of p_*  (confidence)
    entropy  : predictive entropy of p_* in nats (total uncertainty)
    mi       : mutual information (epistemic uncertainty). Empty (NaN) for the
               plain baseline, because one deterministic model has no MI.

How Max / Dima save results (from their own scripts):

    from results_io import save_results
    # probs:   numpy array [N, 4]  (mean probabilities)
    # samples: numpy array [T, N, 4] with the probabilities of every MC pass /
    #          ensemble member -> used to compute MI. Leave out for the baseline.
    save_results("results/ensemble.csv", names, labels, probs, samples=samples)

And everyone reads them with:

    from results_io import load_results
    df = load_results("results/ensemble.csv")   # checks the format for you
"""

from pathlib import Path

import numpy as np
import pandas as pd

CLASS_NAMES = ["NC", "G3", "G4", "G5"]
PROB_COLS = ["p_nc", "p_g3", "p_g4", "p_g5"]
COLUMNS = ["patch_id", "label", "pred", *PROB_COLS, "maxprob", "entropy", "mi"]
EPS = 1e-12  # avoids log(0)


def entropy(probs):
    """Entropy of each row of probs [N, C] (in nats). Max for 4 classes = ln 4 = 1.386."""
    probs = np.asarray(probs, dtype=np.float64)
    return -(probs * np.log(probs + EPS)).sum(axis=-1)


def mutual_information(samples):
    """
    samples: [T, N, C] probabilities from T stochastic passes (or T ensemble members).
    MI = H(mean of samples) - mean of H(each sample)
       = total uncertainty - aleatoric part  = epistemic uncertainty (always >= 0).
    """
    samples = np.asarray(samples, dtype=np.float64)
    return entropy(samples.mean(axis=0)) - entropy(samples).mean(axis=0)


def make_results_table(names, labels, probs, samples=None):
    """Build the shared table from raw arrays (see module docstring)."""
    probs = np.asarray(probs, dtype=np.float64)
    if samples is not None:
        samples = np.asarray(samples, dtype=np.float64)
        if not np.allclose(samples.mean(axis=0), probs, atol=1e-5):
            raise ValueError("probs must be the mean of samples over the first axis")
    df = pd.DataFrame({"patch_id": list(names), "label": np.asarray(labels, dtype=int)})
    df["pred"] = probs.argmax(axis=1)
    for c, col in enumerate(PROB_COLS):
        df[col] = probs[:, c]
    df["maxprob"] = probs.max(axis=1)
    df["entropy"] = entropy(probs)
    df["mi"] = mutual_information(samples) if samples is not None else np.nan
    return df[COLUMNS]


def save_results(path, names, labels, probs, samples=None):
    df = make_results_table(names, labels, probs, samples)
    check_results(df)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def check_results(df):
    """Raise an error if a results table does not follow the shared format."""
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if not df["label"].isin(range(4)).all() or not df["pred"].isin(range(4)).all():
        raise ValueError("label and pred must be integers 0-3")
    sums = df[PROB_COLS].sum(axis=1)
    if not np.allclose(sums, 1.0, atol=1e-3):
        raise ValueError(f"Probabilities must sum to 1 (found {sums.min():.4f}..{sums.max():.4f})")
    if not (df["pred"] == df[PROB_COLS].to_numpy().argmax(axis=1)).all():
        raise ValueError("pred must equal the argmax of p_nc..p_g5")
    if df["patch_id"].duplicated().any():
        raise ValueError("Duplicate patch_id rows")


def load_results(path):
    df = pd.read_csv(path)
    check_results(df)
    return df

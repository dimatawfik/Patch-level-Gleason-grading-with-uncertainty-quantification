"""
metrics.py - classification + calibration metrics for one or more result files.

Required by the project:   accuracy, confusion matrix, per-class AUC (one-vs-rest)
Extra (one line each):     balanced accuracy, macro-F1, QWK (ordinal grades),
                           ECE / NLL / Brier (calibration, paper 3)

    python metrics.py results/baseline.csv results/mc_dropout.csv results/ensemble.csv
    python metrics.py results/fake/*.csv --out results/fake/metrics     (testing)

Writes into --out (default results/metrics):
    summary.csv                       one row per method (goes into the paper's table)
    confusion_<method>.png            confusion matrix (counts + row %)
    reliability_<method>.png          reliability diagram with ECE (paper 3, Fig. 1 style)
The method name is the file name without .csv (baseline, mc_dropout, ensemble).
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, roc_auc_score)

from results_io import CLASS_NAMES, PROB_COLS, load_results

N_BINS = 15  # same as Guo et al. (paper 3)


# ---------------------------------------------------------------------------
# Calibration (paper 3)
# ---------------------------------------------------------------------------

def calibration_bins(confidence, correct, n_bins=N_BINS):
    """Split predictions into equal-width confidence bins (0, 1/15], (1/15, 2/15], ..."""
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > lo) & (confidence <= hi)
        if in_bin.any():
            rows.append({"lo": lo, "hi": hi, "count": int(in_bin.sum()),
                         "accuracy": correct[in_bin].mean(),
                         "confidence": confidence[in_bin].mean()})
    return pd.DataFrame(rows)


def expected_calibration_error(confidence, correct, n_bins=N_BINS):
    """ECE = sum over bins of (fraction of patches in bin) * |accuracy - confidence|."""
    bins = calibration_bins(confidence, correct, n_bins)
    weights = bins["count"] / len(confidence)
    return float((weights * (bins["accuracy"] - bins["confidence"]).abs()).sum())


def max_calibration_error(confidence, correct, n_bins=N_BINS):
    """MCE = the worst bin's |accuracy - confidence|."""
    bins = calibration_bins(confidence, correct, n_bins)
    return float((bins["accuracy"] - bins["confidence"]).abs().max())


# ---------------------------------------------------------------------------
# All metrics for one result table
# ---------------------------------------------------------------------------

def compute_metrics(df):
    y, pred = df["label"].to_numpy(), df["pred"].to_numpy()
    probs = df[PROB_COLS].to_numpy()
    correct = (y == pred).astype(float)
    conf = df["maxprob"].to_numpy()

    m = {
        "n": len(df),
        "accuracy": correct.mean(),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "qwk": cohen_kappa_score(y, pred, weights="quadratic"),
    }
    # Per-class AUC: class c vs. all other classes, scored with p_c.
    aucs = []
    for c, name in enumerate(CLASS_NAMES):
        is_c = (y == c).astype(int)
        auc = roc_auc_score(is_c, probs[:, c]) if 0 < is_c.sum() < len(y) else np.nan
        m[f"auc_{name}"] = auc
        aucs.append(auc)
    m["auc_macro"] = np.nanmean(aucs)
    # Calibration
    m["ece"] = expected_calibration_error(conf, correct)
    m["mce"] = max_calibration_error(conf, correct)
    m["nll"] = float(-np.log(probs[np.arange(len(y)), y] + 1e-12).mean())
    m["brier"] = float(((probs - np.eye(4)[y]) ** 2).sum(axis=1).mean())
    m["mean_confidence"] = conf.mean()
    return m


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_confusion(df, title, path, normalize_rows=True):
    cm = confusion_matrix(df["label"], df["pred"], labels=range(4))
    row_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(row_pct if normalize_rows else cm, cmap="Blues", vmin=0,
              vmax=1 if normalize_rows else None)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]}\n{100 * row_pct[i, j]:.0f}%", ha="center", va="center",
                    color="white" if row_pct[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xticks(range(4), CLASS_NAMES)
    ax.set_yticks(range(4), CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return cm


def plot_reliability(df, title, path):
    conf = df["maxprob"].to_numpy()
    correct = (df["label"] == df["pred"]).to_numpy().astype(float)
    bins = calibration_bins(conf, correct)
    ece = expected_calibration_error(conf, correct)
    width = 1 / N_BINS
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.bar(bins["lo"], bins["accuracy"], width=width, align="edge", edgecolor="black",
           color="tab:blue", label="Accuracy")
    # Red box between accuracy and confidence in each bin (above the bar when
    # over-confident, inside it when under-confident).
    ax.bar(bins["lo"], (bins["confidence"] - bins["accuracy"]).abs(),
           bottom=np.minimum(bins["confidence"], bins["accuracy"]), width=width, align="edge",
           color="tab:red", alpha=0.35, linewidth=0, label="Gap")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"{title}  (ECE = {100 * ece:.1f}%)", fontsize=10)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Metrics for result CSV files")
    parser.add_argument("files", nargs="+", help="result CSVs in the shared format")
    parser.add_argument("--out", default="results/metrics")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for f in args.files:
        name = Path(f).stem
        df = load_results(f)
        m = compute_metrics(df)
        rows.append({"method": name, **m})
        cm = plot_confusion(df, f"Confusion matrix - {name}", out / f"confusion_{name}.png")
        plot_reliability(df, name, out / f"reliability_{name}.png")
        print(f"\n=== {name} ({m['n']} patches) ===")
        print(f"accuracy {m['accuracy']:.3f} | balanced acc {m['balanced_accuracy']:.3f} | "
              f"macro-F1 {m['macro_f1']:.3f} | QWK {m['qwk']:.3f}")
        print("AUC: " + ", ".join(f"{c}={m[f'auc_{c}']:.3f}" for c in CLASS_NAMES)
              + f" | macro {m['auc_macro']:.3f}")
        print(f"ECE {100 * m['ece']:.2f}% | MCE {100 * m['mce']:.2f}% | NLL {m['nll']:.3f} | "
              f"Brier {m['brier']:.3f} | mean confidence {m['mean_confidence']:.3f}")
        print("Confusion matrix (rows = true, cols = predicted):")
        print(pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_string())

    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False, float_format="%.4f")
    print(f"\nSaved summary.csv and figures to {out}/")


if __name__ == "__main__":
    main()

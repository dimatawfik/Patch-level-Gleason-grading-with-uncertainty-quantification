"""
uncertainty_analysis.py - does the uncertainty actually tell us when the model is wrong?

For every result file and every uncertainty score
    (1 - maxprob, entropy, and mi when it exists) it computes:

1. Uncertainty vs. correctness
   - mean score on correct vs. wrong patches
   - error-detection AUROC: how well the score separates wrong from correct
     predictions (0.5 = useless, 1.0 = perfect)
2. High- vs. low-certainty confusion matrices
   - split the patches at the median entropy (change with --split-quantile):
     the confident half should have far fewer mistakes than the uncertain half
3. Selective prediction / deferral to a pathologist
   - sort patches from most to least certain, keep the most certain fraction
     ("coverage") and send the rest to a pathologist
   - accuracy-vs-coverage curve, AURC (area under the risk-coverage curve,
     lower = better), and a table at 100/90/80/70/50 % coverage

    python uncertainty_analysis.py results/baseline.csv results/mc_dropout.csv results/ensemble.csv
    python uncertainty_analysis.py results/fake/*.csv --out results/fake/uncertainty   (testing)

Writes into --out (default results/uncertainty):
    error_detection.csv, selective_prediction.csv
    certainty_split_<method>.png, coverage_curves.png, uncertainty_boxplots.png
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

from results_io import CLASS_NAMES, load_results

COVERAGES = [1.0, 0.9, 0.8, 0.7, 0.5]
SCORE_LABELS = {"least_conf": "1 - max prob", "entropy": "Entropy", "mi": "Mutual information"}


def uncertainty_scores(df):
    """Higher = more uncertain, for every score that exists in this file."""
    scores = {"least_conf": 1 - df["maxprob"].to_numpy(), "entropy": df["entropy"].to_numpy()}
    if df["mi"].notna().all():
        scores["mi"] = df["mi"].to_numpy()
    return scores


# ---------------------------------------------------------------------------
# 1. Uncertainty vs. correctness
# ---------------------------------------------------------------------------

def error_detection(correct, score):
    wrong = ~correct
    auroc = roc_auc_score(wrong, score) if 0 < wrong.sum() < len(wrong) else np.nan
    return {"mean_if_correct": score[correct].mean(),
            "mean_if_wrong": score[wrong].mean() if wrong.any() else np.nan,
            "error_auroc": auroc}


# ---------------------------------------------------------------------------
# 3. Selective prediction
# ---------------------------------------------------------------------------

def coverage_curve(correct, score):
    """Accuracy of the kept patches when only the k most certain are kept, k = 1..N."""
    order = np.argsort(score, kind="stable")  # most certain first
    kept_correct = correct[order].astype(float)
    k = np.arange(1, len(score) + 1)
    return k / len(score), np.cumsum(kept_correct) / k


def aurc(correct, score):
    """Area under the risk(=error rate)-coverage curve. Lower is better."""
    coverage, acc = coverage_curve(correct, score)
    return float(np.mean(1 - acc))


def accuracy_at_coverage(correct, score, coverage):
    n_keep = max(1, int(round(coverage * len(score))))
    keep = np.argsort(score, kind="stable")[:n_keep]
    return correct[keep].mean(), len(score) - n_keep


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_certainty_split(df, name, threshold, path):
    confident = df["entropy"] <= threshold
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, mask, title in [(axes[0], confident, "High certainty"),
                            (axes[1], ~confident, "Low certainty")]:
        part = df[mask]
        cm = confusion_matrix(part["label"], part["pred"], labels=range(4))
        row_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{cm[i, j]}\n{100 * row_pct[i, j]:.0f}%", ha="center",
                        va="center", fontsize=9,
                        color="white" if row_pct[i, j] > 0.5 else "black")
        acc = (part["label"] == part["pred"]).mean() if len(part) else np.nan
        ax.set_title(f"{title}: {len(part)} patches, acc {acc:.3f}", fontsize=10)
        ax.set_xticks(range(4), CLASS_NAMES)
        ax.set_yticks(range(4), CLASS_NAMES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    fig.suptitle(f"{name}: split at entropy = {threshold:.3f}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_coverage_curves(curves, path):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for (name, score), (coverage, acc) in curves.items():
        style = {"least_conf": ":", "entropy": "-", "mi": "--"}[score]
        ax.plot(coverage, acc, style, label=f"{name} - {SCORE_LABELS[score]}")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Coverage (fraction of patches the model keeps)")
    ax.set_ylabel("Accuracy on kept patches")
    ax.set_title("Selective prediction: defer the most uncertain patches", fontsize=10)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_boxplots(data, path):
    """Entropy of correct vs. wrong predictions, one pair of boxes per method."""
    names = list(data)
    fig, ax = plt.subplots(figsize=(1.8 * len(names) + 2, 4))
    positions, values, colors = [], [], []
    for i, name in enumerate(names):
        correct, ent = data[name]
        values += [ent[correct], ent[~correct]]
        positions += [3 * i, 3 * i + 1]
        colors += ["tab:green", "tab:red"]
    box = ax.boxplot(values, positions=positions, widths=0.8, patch_artist=True, showfliers=False)
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.5)
    ax.set_xticks([3 * i + 0.5 for i in range(len(names))], names)
    ax.set_ylabel("Predictive entropy")
    ax.set_title("Entropy: correct (green) vs. wrong (red)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Uncertainty analysis for result CSVs")
    parser.add_argument("files", nargs="+")
    parser.add_argument("--out", default="results/uncertainty")
    parser.add_argument("--split-quantile", type=float, default=0.5,
                        help="entropy quantile that separates high/low certainty (default median)")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    detection_rows, selective_rows, curves, box_data = [], [], {}, {}
    for f in args.files:
        name = Path(f).stem
        df = load_results(f)
        correct = (df["label"] == df["pred"]).to_numpy()
        box_data[name] = (correct, df["entropy"].to_numpy())

        for score_name, score in uncertainty_scores(df).items():
            detection_rows.append({"method": name, "score": score_name,
                                   **error_detection(correct, score),
                                   "aurc": aurc(correct, score)})
            curves[(name, score_name)] = coverage_curve(correct, score)
            for cov in COVERAGES:
                acc, n_deferred = accuracy_at_coverage(correct, score, cov)
                selective_rows.append({"method": name, "score": score_name, "coverage": cov,
                                       "accuracy": acc, "n_deferred": n_deferred})

        threshold = float(np.quantile(df["entropy"], args.split_quantile))
        plot_certainty_split(df, name, threshold, out / f"certainty_split_{name}.png")

    detection = pd.DataFrame(detection_rows)
    selective = pd.DataFrame(selective_rows)
    detection.to_csv(out / "error_detection.csv", index=False, float_format="%.4f")
    selective.to_csv(out / "selective_prediction.csv", index=False, float_format="%.4f")
    plot_coverage_curves(curves, out / "coverage_curves.png")
    plot_boxplots(box_data, out / "uncertainty_boxplots.png")

    pd.set_option("display.width", 120)
    print("Uncertainty vs. correctness (error_auroc: 0.5 = useless, 1 = perfect; aurc: lower = better)")
    print(detection.round(4).to_string(index=False))
    print("\nAccuracy when only the most certain patches are kept (the rest go to a pathologist)")
    table = selective[selective["score"] == "entropy"].pivot(
        index="method", columns="coverage", values="accuracy")
    table = table[sorted(table.columns, reverse=True)]
    table.columns = [f"{int(100 * c)}%" for c in table.columns]
    print(table.round(3).to_string())
    print(f"\nSaved tables and figures to {out}/")


if __name__ == "__main__":
    main()

"""
make_fake_results.py - creates FAKE prediction files in the shared format, so the
metrics and uncertainty code can be built and tested before the real models exist.

The numbers mean nothing! They are only shaped like real outputs:
  - mistakes are more likely on "hard" patches and usually go to a NEIGHBOURING
    grade (G3 <-> G4 is the classic confusion), like a real ordinal problem;
  - the baseline is over-confident (paper 3), MC dropout / ensemble give several
    noisy predictions per patch, so they also get a mutual-information column.

    python make_fake_results.py                (uses the real test-set names and labels)
    python make_fake_results.py --synthetic    (no data needed: made-up names/labels)

Output: results/fake/baseline.csv, results/fake/mc_dropout.csv, results/fake/ensemble.csv
Never put these numbers in the paper.
"""

import argparse
from pathlib import Path

import numpy as np

from results_io import save_results


def get_names_and_labels(synthetic, n=2122, seed=0):
    if not synthetic:
        try:
            from dataset import get_data_root, read_split
            test = read_split(get_data_root(), "test")
            return test["image_name"].tolist(), test["label"].to_numpy()
        except (FileNotFoundError, ImportError) as err:
            print(f"Could not read the real test split ({err}); using synthetic labels.")
    rng = np.random.default_rng(seed)
    labels = rng.choice(4, size=n, p=[0.30, 0.19, 0.40, 0.11])  # roughly SICAPv2 test mix
    return [f"fake_{i:05d}.jpg" for i in range(n)], labels


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def fake_logits(labels, rng):
    """One 'model': logits that favour the true class, less so for hard patches."""
    n = len(labels)
    difficulty = rng.beta(2, 5, size=n)  # most patches easy, some hard
    logits = rng.normal(0, 1, size=(n, 4))
    distance = np.abs(np.arange(4)[None, :] - labels[:, None])  # how many grades away
    # true class gets a big boost, neighbouring grades a smaller one
    logits += (3.0 * (distance == 0) + 1.2 * (distance == 1)) * (1 - difficulty[:, None]) * 2
    return logits, difficulty


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--out", default="results/fake")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    names, labels = get_names_and_labels(args.synthetic, seed=args.seed)
    base_logits, difficulty = fake_logits(labels, rng)
    out = Path(args.out)

    # Baseline: one deterministic model, over-confident (logits scaled up).
    probs = softmax(base_logits * 1.8)
    save_results(out / "baseline.csv", names, labels, probs)

    # MC dropout: T=30 noisy passes of the same model; noise bigger on hard patches.
    T = 30
    noise = rng.normal(0, 1, size=(T, *base_logits.shape)) * (0.5 + 2.5 * difficulty[None, :, None])
    samples = softmax(base_logits[None] + noise)
    save_results(out / "mc_dropout.csv", names, labels, samples.mean(axis=0), samples=samples)

    # Deep ensemble: M=5 models that each make their own mistakes.
    M = 5
    members = np.stack([softmax(base_logits + rng.normal(0, 1, size=base_logits.shape)
                                * (0.8 + 3.0 * difficulty[:, None])) for _ in range(M)])
    save_results(out / "ensemble.csv", names, labels, members.mean(axis=0), samples=members)

    print(f"Wrote fake results for {len(labels)} patches to {out}/ (baseline, mc_dropout, ensemble)")


if __name__ == "__main__":
    main()

# Patch-level Gleason grading with uncertainty quantification

CP8321 mini-project 6. Classify SICAPv2 prostate biopsy patches into
**NC (benign), G3, G4, G5** with ResNet-18, and estimate uncertainty with
**MC dropout** and a **deep ensemble** so uncertain patches can be deferred to a pathologist.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

Put the dataset next to the repo (or pass `--data-root` / set `SICAP_ROOT`):

```
CP8321/GleasonProject/
├── data/SICAPv2/        images/, masks/, partition/, wsi_labels.xlsx
└── Patch-level-Gleason-grading-with-uncertainty-quantification/   (this repo)
```

Check that everything is found (prints split sizes, class counts, class weights):

```bash
python dataset.py --small 200
```

## Files

| File | What it does | Owner |
|---|---|---|
| `dataset.py` | SICAPv2 loader, official patient-wise split, leakage check, augmentations, class weights | Nazafarin |
| `results_io.py` | The shared prediction-file format (`save_results` / `load_results`), entropy and MI | Nazafarin |
| `metrics.py` | Accuracy, confusion matrix, per-class AUC, QWK, ECE / reliability diagrams | Nazafarin |
| `uncertainty_analysis.py` | Uncertainty vs. correctness, high/low-certainty confusion matrices, accuracy-vs-coverage (deferral) | Nazafarin |
| `make_fake_results.py` | Fake result files for testing the analysis before training is done | Nazafarin |
| `train.py` | ResNet-18 training (baseline + ensemble members) | Max |
| `mc_dropout.py` | MC dropout inference | Dima |

## Split (official SICAPv2, patient-wise)

| Split | Patches | Patients | NC | G3 | G4 | G5 |
|---|---|---|---|---|---|---|
| train (Val1/Train) | 7,472 | 56 | 3,088 | 1,204 | 2,662 | 518 |
| val (Val1/Test) | 2,487 | 18 | 685 | 625 | 979 | 198 |
| test (Test) | 2,122 | 21 | 644 | 393 | 853 | 232 |

G4 cribriform (G4C) patches are also marked G4 in the partition files, so they are G4 here.
Class weights for the loss (train split): NC 0.605, G3 1.551, G4 0.702, G5 3.606.

## Shared results format

Every method saves its **test-set** predictions with `results_io.save_results(...)` to
`results/<method>.csv` (`baseline.csv`, `mc_dropout.csv`, `ensemble.csv`):

```
patch_id, label, pred, p_nc, p_g3, p_g4, p_g5, maxprob, entropy, mi
```

```python
from results_io import save_results
save_results("results/baseline.csv", names, labels, probs)                       # probs [N, 4]
save_results("results/mc_dropout.csv", names, labels, samples.mean(0), samples=samples)  # samples [T, N, 4]
save_results("results/ensemble.csv", names, labels, members.mean(0), samples=members)    # members [5, N, 4]
```

Also keep the raw logits (`results/<method>_logits.npy`) in case we need them later.

## Evaluation

```bash
python metrics.py results/baseline.csv results/mc_dropout.csv results/ensemble.csv
python uncertainty_analysis.py results/baseline.csv results/mc_dropout.csv results/ensemble.csv
```

Test the pipeline without trained models:

```bash
python make_fake_results.py
python metrics.py results/fake/baseline.csv results/fake/mc_dropout.csv results/fake/ensemble.csv --out results/fake/metrics
python uncertainty_analysis.py results/fake/baseline.csv results/fake/mc_dropout.csv results/fake/ensemble.csv --out results/fake/uncertainty
```

`results/` is git-ignored: share final CSVs/figures through the team drive.

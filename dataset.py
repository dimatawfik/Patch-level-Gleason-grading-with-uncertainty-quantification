"""
dataset.py - loads SICAPv2 patches and splits them into train / validation / test.

Split (official SICAPv2 patient-wise partition, no patient appears in two splits):
    train      -> partition/Validation/Val1/Train.xlsx   (7,472 patches)
    validation -> partition/Validation/Val1/Test.xlsx    (2,487 patches)
    test       -> partition/Test/Test.xlsx               (2,122 patches)

Classes (label number -> name):
    0 = NC (benign / non-cancerous), 1 = G3, 2 = G4, 3 = G5

How to use it from another script (e.g. Max's train.py):
    from dataset import get_dataloaders
    loaders = get_dataloaders(batch_size=32)
    for images, labels, names in loaders["train"]:
        ...

Class weights for the weighted loss (computed from the train split):
    from dataset import get_class_weights
    criterion = torch.nn.CrossEntropyLoss(weight=get_class_weights().to(device))

Each batch gives:
    images: tensor [batch, 3, 224, 224]
    labels: tensor [batch]  (0-3)
    names:  list of image file names (so results can be saved one row per image)

Quick check from the terminal:
    python dataset.py --small 200        (laptop: only 200 images per split)
    python dataset.py                    (full data, e.g. on Max's computer)
    python dataset.py --data-root D:/somewhere/SICAPv2   (if the data is elsewhere)
"""

import argparse
import os
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# ---------------------------------------------------------------------------
# Settings shared by the whole team
# ---------------------------------------------------------------------------

CLASS_NAMES = ["NC", "G3", "G4", "G5"]  # column order in the xlsx files = label 0..3
IMAGE_SIZE = 224

# ImageNet mean/std, because ResNet-18 is pretrained on ImageNet
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

SPLIT_FILES = {
    "train": "partition/Validation/Val1/Train.xlsx",
    "val": "partition/Validation/Val1/Test.xlsx",
    "test": "partition/Test/Test.xlsx",
}

# Default data location: <repo>/../data/SICAPv2 (data folder sits next to the repo).
# Override with the SICAP_ROOT environment variable or --data-root.
DEFAULT_DATA_ROOT = Path(__file__).resolve().parent.parent / "data" / "SICAPv2"


def get_data_root(data_root=None):
    root = Path(data_root or os.environ.get("SICAP_ROOT") or DEFAULT_DATA_ROOT)
    if not (root / "images").is_dir():
        raise FileNotFoundError(
            f"Could not find SICAPv2 at {root}. It should contain 'images/' and "
            f"'partition/'. Pass --data-root or set SICAP_ROOT."
        )
    return root


# ---------------------------------------------------------------------------
# 1. Read the split tables
# ---------------------------------------------------------------------------

def read_split(data_root, split):
    """Return a table with columns: image_name, label (0-3), slide_id."""
    df = pd.read_excel(Path(data_root) / SPLIT_FILES[split])
    # The xlsx has one-hot columns NC, G3, G4, G5 -> turn them into one number.
    df["label"] = df[CLASS_NAMES].to_numpy().argmax(axis=1)
    df["slide_id"] = df["image_name"].str.split("_").str[0]
    return df[["image_name", "label", "slide_id"]].reset_index(drop=True)


def check_no_patient_leakage(data_root, tables):
    """Stop with an error if any patient is in more than one split."""
    wsi = pd.read_excel(Path(data_root) / "wsi_labels.xlsx")
    slide_to_patient = dict(zip(wsi["slide_id"].astype(str), wsi["patient_id"]))
    patients = {
        split: set(df["slide_id"].map(slide_to_patient)) for split, df in tables.items()
    }
    splits = list(patients)
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            shared = patients[splits[i]] & patients[splits[j]]
            if shared:
                raise RuntimeError(
                    f"Patient leakage: {len(shared)} patients in both "
                    f"{splits[i]} and {splits[j]}"
                )
    return {split: len(p) for split, p in patients.items()}


def get_class_weights(data_root=None):
    """
    Weights for the weighted cross-entropy loss, from the TRAIN split only.

    weight[c] = total / (4 * count[c])  -> rare classes (e.g. G5) count more,
    and a perfectly balanced dataset would give weight 1.0 for every class.

    Usage (Max's train.py):
        criterion = torch.nn.CrossEntropyLoss(weight=get_class_weights().to(device))
    """
    train = read_split(get_data_root(data_root), "train")
    counts = train["label"].value_counts().reindex(range(len(CLASS_NAMES)), fill_value=0)
    if (counts == 0).any():
        raise ValueError(f"A class has no training patches: {counts.to_dict()}")
    weights = len(train) / (len(CLASS_NAMES) * counts.to_numpy())
    return torch.tensor(weights, dtype=torch.float32)


# ---------------------------------------------------------------------------
# 2. Image transforms (resize + augmentation)
# ---------------------------------------------------------------------------

def get_transforms(train):
    if train:
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            # Tissue has no "up" or "left", so flips and 90-degree turns are safe.
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomChoice([transforms.RandomRotation((a, a)) for a in (0, 90, 180, 270)]),
            # Simple stain augmentation: small random changes in H&E colour.
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
    # Validation / test: no randomness, so results are repeatable.
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


# ---------------------------------------------------------------------------
# 3. The PyTorch Dataset
# ---------------------------------------------------------------------------

class SicapDataset(Dataset):
    def __init__(self, data_root, table, transform):
        self.image_dir = Path(data_root) / "images"
        self.table = table
        self.transform = transform

    def __len__(self):
        return len(self.table)

    def __getitem__(self, i):
        row = self.table.iloc[i]
        image = Image.open(self.image_dir / row["image_name"]).convert("RGB")
        return self.transform(image), int(row["label"]), row["image_name"]


# ---------------------------------------------------------------------------
# 4. One function that builds everything
# ---------------------------------------------------------------------------

def get_dataloaders(data_root=None, batch_size=32, num_workers=0, small=None, seed=0):
    """
    Returns {"train": DataLoader, "val": DataLoader, "test": DataLoader}.

    small:       if set (e.g. 200), keep only that many random images per split,
                 for quick testing on a laptop.
    num_workers: 0 is safest on a laptop / Windows; Max can try 4 on the GPU machine.
    seed:        controls the shuffling order (Max changes it per ensemble model).
    """
    root = get_data_root(data_root)
    tables = {split: read_split(root, split) for split in SPLIT_FILES}
    check_no_patient_leakage(root, tables)

    if small:
        tables = {
            split: df.sample(n=min(small, len(df)), random_state=seed).reset_index(drop=True)
            for split, df in tables.items()
        }

    generator = torch.Generator().manual_seed(seed)
    loaders = {}
    for split, df in tables.items():
        is_train = split == "train"
        loaders[split] = DataLoader(
            SicapDataset(root, df, get_transforms(train=is_train)),
            batch_size=batch_size,
            shuffle=is_train,  # only shuffle training data
            num_workers=num_workers,
            generator=generator if is_train else None,
            pin_memory=torch.cuda.is_available(),
        )
    return loaders


# ---------------------------------------------------------------------------
# Run this file directly to check that everything works
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check the SICAPv2 data loader")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--small", type=int, default=None, help="images per split, e.g. 200")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    root = get_data_root(args.data_root)
    print(f"Data folder: {root}\n")

    full = {split: read_split(root, split) for split in SPLIT_FILES}
    n_patients = check_no_patient_leakage(root, full)
    total = sum(len(df) for df in full.values())
    # Round percentages so they always add up to exactly 100 (largest remainder):
    # round everything down, then give the leftover points to the splits that
    # lost the most in rounding.
    exact = {split: 100 * len(df) / total for split, df in full.items()}
    pct = {split: int(p) for split, p in exact.items()}
    leftover = 100 - sum(pct.values())
    for split in sorted(exact, key=lambda s: exact[s] - pct[s], reverse=True)[:leftover]:
        pct[split] += 1
    print("Full split (patient-wise, no leakage):")
    for split, df in full.items():
        counts = df["label"].value_counts().reindex(range(4), fill_value=0)
        per_class = ", ".join(f"{CLASS_NAMES[c]}={counts[c]}" for c in range(4))
        print(f"  {split:5s}: {len(df):5d} patches ({pct[split]:3d}%), "
              f"{n_patients[split]:3d} patients | {per_class}")

    weights = get_class_weights(args.data_root)
    print("\nClass weights for the loss (from train split): " +
          ", ".join(f"{CLASS_NAMES[c]}={w:.3f}" for c, w in enumerate(weights.tolist())))

    missing = [n for df in full.values() for n in df["image_name"]
               if not (root / "images" / n).exists()]
    print(f"\nMissing image files: {len(missing)}")

    loaders = get_dataloaders(args.data_root, args.batch_size, args.num_workers, args.small)
    print(f"\nLoading one batch from each split"
          f"{f' (small mode: {args.small} images per split)' if args.small else ''}:")
    for split, loader in loaders.items():
        images, labels, names = next(iter(loader))
        print(f"  {split:5s}: images {tuple(images.shape)}, labels {labels[:8].tolist()}..., "
              f"first file {names[0]}")

    print("\nAll good! The data loader works.")

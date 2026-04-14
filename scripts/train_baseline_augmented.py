"""
scripts/train_baseline_augmented.py

Augmented baseline: MobileNetV3-Small trained on FF++ frames with stronger
augmentation for improved cross-dataset generalization.

Controlled experiment vs. original baseline:
- same architecture, same CSVs, same loss/optimizer family
- stronger train-time augmentation only

Saves:
    models/mobilenetv3_baseline_augmented.pth
    results/metrics/mobilenetv3_baseline_augmented_metrics.txt
    results/plots/mobilenetv3_baseline_augmented_loss.png
    results/plots/mobilenetv3_baseline_augmented_accuracy.png

Run:
    python scripts/train_baseline_augmented.py
"""

# =========================
# Imports
# =========================

import os
import sys
import time
import random
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from torchvision import transforms
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

from sklearn.metrics import (
    precision_recall_fscore_support,
    classification_report,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =========================
# Config
# =========================

SEED         = 42
EPOCHS       = 8
BATCH_SIZE   = 32
LR           = 1e-4
WEIGHT_DECAY = 1e-4
IMG_SIZE     = 224

PROJECT_ROOT = Path(".")

TRAIN_CSV    = PROJECT_ROOT / "data" / "metadata" / "train.csv"
VAL_CSV      = PROJECT_ROOT / "data" / "metadata" / "val.csv"
MODEL_OUT    = PROJECT_ROOT / "models" / "mobilenetv3_baseline_augmented.pth"
METRICS_OUT  = PROJECT_ROOT / "results" / "metrics" / "mobilenetv3_baseline_augmented_metrics.txt"
LOSS_PLOT    = PROJECT_ROOT / "results" / "plots" / "mobilenetv3_baseline_augmented_loss.png"
ACC_PLOT     = PROJECT_ROOT / "results" / "plots" / "mobilenetv3_baseline_augmented_accuracy.png"

LABEL_MAP    = {"real": 0, "fake": 1}


# =========================
# Reproducibility
# =========================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =========================
# Custom transform: Gaussian blur
# =========================

class RandomGaussianBlur:
    """Apply Gaussian blur with a given probability."""
    def __init__(self, prob: float = 0.2, radius_range: Tuple[float, float] = (0.1, 1.5)):
        self.prob = prob
        self.radius_range = radius_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.prob:
            radius = random.uniform(*self.radius_range)
            img = img.filter(ImageFilter.GaussianBlur(radius=radius))
        return img


# =========================
# Dataset
# =========================

class FrameDataset(Dataset):
    """
    Frame-level dataset loaded from metadata CSV.

    CSV columns: dataset, video_path, label, frame_index, image_path, width, height
    Labels: 'real' -> 0, 'fake' -> 1
    """

    def __init__(self, df: pd.DataFrame, transform: transforms.Compose):
        self.df = df.reset_index(drop=True)
        self.transform = transform

        unexpected = set(self.df["label"].unique()) - set(LABEL_MAP.keys())
        if unexpected:
            raise ValueError(f"Unexpected labels in CSV: {unexpected}")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        img = Image.open(row["image_path"]).convert("RGB")
        img = self.transform(img)
        label = torch.tensor(LABEL_MAP[row["label"]], dtype=torch.float32)
        return img, label


# =========================
# Class-weighted loss
# =========================

def compute_pos_weight(df: pd.DataFrame) -> torch.Tensor:
    """
    Compute pos_weight for BCEWithLogitsLoss from class distribution.
    pos_weight = num_negative / num_positive
    """
    counts = df["label"].value_counts()
    n_real = counts.get("real", 1)
    n_fake = counts.get("fake", 1)
    pos_weight = torch.tensor([n_real / n_fake], dtype=torch.float32)
    return pos_weight


# =========================
# Model
# =========================

def build_model() -> nn.Module:
    """MobileNetV3-Small with pretrained ImageNet weights, binary output."""
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, 1)
    return model


# =========================
# Train / eval loops
# =========================

def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images).squeeze(1)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)
        preds = (torch.sigmoid(logits) >= 0.5).float()
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


def eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float, float, float, str]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images).squeeze(1)
            loss = criterion(logits, labels)

            running_loss += loss.item() * labels.size(0)
            preds = (torch.sigmoid(logits) >= 0.5).float()

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    val_loss = running_loss / total
    val_acc = correct / total

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="binary", zero_division=0
    )
    report = classification_report(
        all_labels, all_preds,
        target_names=["real", "fake"],
        zero_division=0,
    )

    return val_loss, val_acc, precision, recall, f1, report


# =========================
# Plotting
# =========================

def plot_and_save(
    train_vals: List[float],
    val_vals: List[float],
    ylabel: str,
    save_path: Path,
) -> None:
    plt.figure(figsize=(8, 5))
    epochs = range(1, len(train_vals) + 1)
    plt.plot(epochs, train_vals, "bo-", label="Train")
    plt.plot(epochs, val_vals, "ro-", label="Val")
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(f"Augmented Baseline – {ylabel}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# =========================
# Save metrics
# =========================

def save_metrics(
    path: Path,
    history: Dict,
    best_epoch: int,
    best_val_f1: float,
    best_report: str,
    train_df: pd.DataFrame,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write("Augmented Baseline: MobileNetV3-Small\n")
        f.write("=" * 60 + "\n\n")

        # Training distribution
        f.write("Training set class distribution:\n")
        dist = train_df["label"].value_counts()
        for cls, count in dist.items():
            f.write(f"  {cls}: {count}\n")
        f.write(f"  Total: {len(train_df)}\n\n")

        # Augmentation summary
        f.write("Augmentation applied (train only):\n")
        f.write("  - RandomHorizontalFlip (p=0.5)\n")
        f.write("  - ColorJitter (brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05)\n")
        f.write("  - RandomGaussianBlur (p=0.2, radius 0.1-1.5)\n")
        f.write("  - RandomAffine (degrees=5, translate=(0.05, 0.05), scale=(0.95, 1.05))\n")
        f.write("  - RandomGrayscale (p=0.05)\n\n")

        # Best epoch
        f.write(f"Best epoch : {best_epoch}\n")
        f.write(f"Best val F1: {best_val_f1:.4f}\n\n")

        # Epoch-wise history
        f.write("Epoch metrics:\n")
        for i in range(len(history["train_loss"])):
            f.write(
                f"  Epoch {i+1:02d}: "
                f"train_loss={history['train_loss'][i]:.4f}, "
                f"train_acc={history['train_acc'][i]:.4f}, "
                f"val_loss={history['val_loss'][i]:.4f}, "
                f"val_acc={history['val_acc'][i]:.4f}, "
                f"val_prec={history['val_precision'][i]:.4f}, "
                f"val_rec={history['val_recall'][i]:.4f}, "
                f"val_f1={history['val_f1'][i]:.4f}\n"
            )

        # Classification report
        f.write("\nBest epoch classification report (validation):\n")
        f.write(best_report)


# =========================
# Main
# =========================

def main():
    set_seed(SEED)

    # Create output directories
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    METRICS_OUT.parent.mkdir(parents=True, exist_ok=True)
    LOSS_PLOT.parent.mkdir(parents=True, exist_ok=True)
    ACC_PLOT.parent.mkdir(parents=True, exist_ok=True)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load CSVs
    for p in [TRAIN_CSV, VAL_CSV]:
        if not p.exists():
            print(f"[ERROR] CSV not found: {p}")
            sys.exit(1)

    train_df = pd.read_csv(TRAIN_CSV)
    val_df   = pd.read_csv(VAL_CSV)

    print(f"Train frames: {len(train_df)}  |  Val frames: {len(val_df)}")
    print("Train label distribution:", train_df["label"].value_counts().to_dict())

    # Transforms
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(
            brightness=0.3,
            contrast=0.3,
            saturation=0.2,
            hue=0.05,
        ),
        RandomGaussianBlur(prob=0.2, radius_range=(0.1, 1.5)),
        transforms.RandomAffine(
            degrees=5,
            translate=(0.05, 0.05),
            scale=(0.95, 1.05),
        ),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    # Datasets
    train_dataset = FrameDataset(train_df, transform=train_transform)
    val_dataset   = FrameDataset(val_df,   transform=val_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    # Model
    model = build_model().to(device)

    # Class-weighted loss
    pos_weight = compute_pos_weight(train_df).to(device)
    print(f"BCEWithLogitsLoss pos_weight: {pos_weight.item():.4f}")
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # Optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    # Training loop
    best_val_f1   = -1.0
    best_epoch    = -1
    best_state    = None
    best_report   = ""

    history = {
        "train_loss": [], "train_acc": [],
        "val_loss":   [], "val_acc":   [],
        "val_precision": [], "val_recall": [], "val_f1": [],
    }

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()

        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc, val_prec, val_rec, val_f1, val_report = eval_epoch(
            model, val_loader, criterion, device
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_precision"].append(val_prec)
        history["val_recall"].append(val_rec)
        history["val_f1"].append(val_f1)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch  = epoch
            best_state  = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_report = val_report

        elapsed = time.time() - t0
        print(
            f"Epoch [{epoch:02d}/{EPOCHS}] ({elapsed:.1f}s) "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
            f"prec={val_prec:.4f} rec={val_rec:.4f} F1={val_f1:.4f}"
        )

    # Save best model
    torch.save(
        {
            "model_state_dict": best_state,
            "best_epoch": best_epoch,
            "best_val_f1": best_val_f1,
            "config": {
                "backbone": "mobilenet_v3_small",
                "img_size": IMG_SIZE,
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                "lr": LR,
                "weight_decay": WEIGHT_DECAY,
                "seed": SEED,
                "augmented": True,
            },
        },
        MODEL_OUT,
    )
    print(f"Best model saved: {MODEL_OUT}")

    # Save metrics
    save_metrics(
        path=METRICS_OUT,
        history=history,
        best_epoch=best_epoch,
        best_val_f1=best_val_f1,
        best_report=best_report,
        train_df=train_df,
    )
    print(f"Metrics saved: {METRICS_OUT}")

    # Save plots
    plot_and_save(history["train_loss"], history["val_loss"], "Loss",     LOSS_PLOT)
    plot_and_save(history["train_acc"],  history["val_acc"],  "Accuracy", ACC_PLOT)
    print(f"Plots saved: {LOSS_PLOT}, {ACC_PLOT}")


if __name__ == "__main__":
    main()

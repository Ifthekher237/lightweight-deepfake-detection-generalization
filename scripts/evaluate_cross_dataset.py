"""
scripts/evaluate_cross_dataset.py

Cross-dataset evaluation: MobileNetV3-Small baseline (trained on FF++)
evaluated on Celeb-DF v2 test set.

Loads:
    models/mobilenetv3_baseline.pth
    data/metadata/celebdf_test_frames.csv

Saves:
    results/metrics/cross_dataset_celebdf_metrics.txt
    results/plots/cross_dataset_celebdf_confusion_matrix.png

Run:
    python scripts/evaluate_cross_dataset.py
"""

# =========================
# Imports
# =========================

import os
import sys
import csv
from pathlib import Path
from typing import Tuple, List, Dict

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from torchvision import transforms
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

from sklearn.metrics import (
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =========================
# Paths (relative to project root)
# =========================

PROJECT_ROOT = Path(".")

MODEL_PATH         = PROJECT_ROOT / "models" / "mobilenetv3_baseline.pth"
TEST_CSV_PATH      = PROJECT_ROOT / "data" / "metadata" / "celebdf_test_frames.csv"
METRICS_OUT_PATH   = PROJECT_ROOT / "results" / "metrics" / "cross_dataset_celebdf_metrics.txt"
CM_PLOT_OUT_PATH   = PROJECT_ROOT / "results" / "plots" / "cross_dataset_celebdf_confusion_matrix.png"


# =========================
# Dataset
# =========================

class FrameDataset(Dataset):
    """
    Frame-level dataset loaded from a metadata CSV.

    Expected columns:
        image_path, label
    Labels: 'real' -> 0, 'fake' -> 1
    """

    LABEL_MAP = {"real": 0, "fake": 1}

    def __init__(self, df: pd.DataFrame, transform: transforms.Compose):
        self.df = df.reset_index(drop=True)
        self.transform = transform

        # Validate labels
        unique_labels = set(self.df["label"].unique())
        unexpected = unique_labels - set(self.LABEL_MAP.keys())
        if unexpected:
            raise ValueError(f"Unexpected labels found in CSV: {unexpected}")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        img_path = row["image_path"]
        label_str = row["label"]

        img = Image.open(img_path).convert("RGB")
        img = self.transform(img)

        label = torch.tensor(self.LABEL_MAP[label_str], dtype=torch.float32)
        return img, label


# =========================
# Model
# =========================

def build_model() -> nn.Module:
    """
    Reconstruct same MobileNetV3-Small architecture used in baseline training.
    Final classifier outputs 1 logit for binary classification.
    """
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)

    # Replace final layer to match trained weights
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, 1)

    return model


def load_model(model: nn.Module, model_path: Path, device: torch.device) -> nn.Module:
    """Load saved state dict into model."""
    if not model_path.exists():
        print(f"[ERROR] Model weights not found: {model_path}")
        sys.exit(1)

    checkpoint = torch.load(model_path, map_location=device)

    # Handle both raw state_dict and checkpoint dict
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model


# =========================
# Evaluation
# =========================

def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float, float, float, List, List, str, np.ndarray]:
    """
    Run inference on test set.

    Returns:
        test_loss, test_acc, precision, recall, f1,
        all_labels, all_preds, clf_report, conf_matrix
    """
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    all_labels = []
    all_preds = []

    with torch.no_grad():
        for batch in dataloader:
            images, labels = batch
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images).squeeze(1)
            loss = criterion(logits, labels)

            running_loss += loss.item() * labels.size(0)

            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()

            all_labels.extend(labels.cpu().numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    test_loss = running_loss / total if total > 0 else 0.0
    test_acc = correct / total if total > 0 else 0.0

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="binary", zero_division=0
    )

    clf_report = classification_report(
        all_labels, all_preds,
        target_names=["real", "fake"],
        zero_division=0,
    )

    conf_matrix = confusion_matrix(all_labels, all_preds)

    return test_loss, test_acc, precision, recall, f1, all_labels, all_preds, clf_report, conf_matrix


# =========================
# Confusion matrix plot
# =========================

def save_confusion_matrix_plot(
    cm: np.ndarray,
    save_path: Path,
    class_names: List[str] = ["real", "fake"],
) -> None:
    """Plot and save confusion matrix."""
    fig, ax = plt.subplots(figsize=(6, 5))

    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)

    tick_marks = range(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(class_names, fontsize=12)
    ax.set_yticklabels(class_names, fontsize=12)

    # Annotate cells
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=14,
            )

    ax.set_ylabel("True label", fontsize=12)
    ax.set_xlabel("Predicted label", fontsize=12)
    ax.set_title("Confusion Matrix\nCross-Dataset Eval: FF++ → Celeb-DF v2", fontsize=12)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# =========================
# Save metrics
# =========================

def save_metrics(
    metrics_path: Path,
    test_df: pd.DataFrame,
    test_loss: float,
    test_acc: float,
    precision: float,
    recall: float,
    f1: float,
    clf_report: str,
    conf_matrix: np.ndarray,
) -> None:
    """Write all metrics to a text file."""
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    with metrics_path.open("w", encoding="utf-8") as f:
        f.write("Cross-Dataset Evaluation Results\n")
        f.write("Train set : FaceForensics++ (frame-level baseline)\n")
        f.write("Test set  : Celeb-DF v2\n")
        f.write("=" * 60 + "\n\n")

        # Class distribution
        f.write("Test Set Class Distribution:\n")
        dist = test_df["label"].value_counts()
        for cls, count in dist.items():
            f.write(f"  {cls}: {count} frames\n")
        f.write(f"  Total: {len(test_df)} frames\n\n")

        # Metrics
        f.write("Evaluation Metrics:\n")
        f.write(f"  Test Loss     : {test_loss:.4f}\n")
        f.write(f"  Test Accuracy : {test_acc:.4f}\n")
        f.write(f"  Precision     : {precision:.4f}\n")
        f.write(f"  Recall        : {recall:.4f}\n")
        f.write(f"  F1-Score      : {f1:.4f}\n\n")

        # Confusion matrix
        f.write("Confusion Matrix:\n")
        f.write("  (Rows = True label, Cols = Predicted label)\n")
        f.write("  Classes: [real=0, fake=1]\n\n")
        for row in conf_matrix:
            f.write("  " + "  ".join(str(v) for v in row) + "\n")
        f.write("\n")

        # Full classification report
        f.write("Classification Report:\n")
        f.write(clf_report)
        f.write("\n")


# =========================
# Main
# =========================

def main():
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load test CSV
    if not TEST_CSV_PATH.exists():
        print(f"[ERROR] Test CSV not found: {TEST_CSV_PATH}")
        sys.exit(1)

    test_df = pd.read_csv(TEST_CSV_PATH)
    print(f"Loaded test CSV: {TEST_CSV_PATH} ({len(test_df)} rows)")

    # Drop rows with missing image paths
    before = len(test_df)
    test_df = test_df.dropna(subset=["image_path", "label"]).reset_index(drop=True)
    after = len(test_df)
    if before != after:
        print(f"[WARN] Dropped {before - after} rows with missing image_path or label.")

    # Print class distribution
    dist = test_df["label"].value_counts()
    print("Test set class distribution:")
    for cls, count in dist.items():
        print(f"  {cls}: {count}")

    # Transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    # Dataset and dataloader
    test_dataset = FrameDataset(test_df, transform=transform)
    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    # Build and load model
    print(f"Loading model from: {MODEL_PATH}")
    model = build_model()
    model = load_model(model, MODEL_PATH, device)

    # Loss
    criterion = nn.BCEWithLogitsLoss()

    # Evaluate
    print("Running evaluation...")
    (
        test_loss,
        test_acc,
        precision,
        recall,
        f1,
        all_labels,
        all_preds,
        clf_report,
        conf_matrix,
    ) = evaluate(model, test_loader, criterion, device)

    # Print metrics to terminal
    print("\n========== Cross-Dataset Evaluation Results ==========")
    print(f"  Model trained on : FaceForensics++")
    print(f"  Evaluated on     : Celeb-DF v2")
    print(f"  Test Loss        : {test_loss:.4f}")
    print(f"  Test Accuracy    : {test_acc:.4f}")
    print(f"  Precision        : {precision:.4f}")
    print(f"  Recall           : {recall:.4f}")
    print(f"  F1-Score         : {f1:.4f}")
    print("\nClassification Report:")
    print(clf_report)

    # Save metrics text file
    save_metrics(
        metrics_path=METRICS_OUT_PATH,
        test_df=test_df,
        test_loss=test_loss,
        test_acc=test_acc,
        precision=precision,
        recall=recall,
        f1=f1,
        clf_report=clf_report,
        conf_matrix=conf_matrix,
    )
    print(f"Metrics saved: {METRICS_OUT_PATH}")

    # Save confusion matrix plot
    save_confusion_matrix_plot(
        cm=conf_matrix,
        save_path=CM_PLOT_OUT_PATH,
    )
    print(f"Confusion matrix plot saved: {CM_PLOT_OUT_PATH}")


if __name__ == "__main__":
    main()

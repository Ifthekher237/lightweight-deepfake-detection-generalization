"""
scripts/evaluate_cross_dataset_augmented.py

Cross-dataset evaluation: Augmented MobileNetV3-Small baseline (trained on FF++)
evaluated on Celeb-DF v2 test set.

Loads:
    models/mobilenetv3_baseline_augmented.pth
    data/metadata/celebdf_test_frames.csv

Saves:
    results/metrics/cross_dataset_celebdf_augmented_metrics.txt
    results/plots/cross_dataset_celebdf_augmented_confusion_matrix.png

Run:
    python scripts/evaluate_cross_dataset_augmented.py
"""

# =========================
# Imports
# =========================

import os
import sys
from pathlib import Path
from typing import List, Tuple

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

PROJECT_ROOT   = Path(".")
MODEL_PATH     = PROJECT_ROOT / "models" / "mobilenetv3_baseline_augmented.pth"
TEST_CSV_PATH  = PROJECT_ROOT / "data" / "metadata" / "celebdf_test_frames.csv"
METRICS_OUT    = PROJECT_ROOT / "results" / "metrics" / "cross_dataset_celebdf_augmented_metrics.txt"
CM_PLOT_OUT    = PROJECT_ROOT / "results" / "plots" / "cross_dataset_celebdf_augmented_confusion_matrix.png"

LABEL_MAP      = {"real": 0, "fake": 1}


# =========================
# Dataset
# =========================

class FrameDataset(Dataset):
    """
    Frame-level dataset from metadata CSV.
    CSV columns: dataset, video_path, label, frame_index, image_path, width, height
    Labels: 'real' -> 0, 'fake' -> 1
    """

    def __init__(self, df: pd.DataFrame, transform: transforms.Compose):
        self.df = df.reset_index(drop=True)
        self.transform = transform

        unexpected = set(self.df["label"].unique()) - set(LABEL_MAP.keys())
        if unexpected:
            raise ValueError(f"Unexpected labels found in CSV: {unexpected}")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        img = Image.open(row["image_path"]).convert("RGB")
        img = self.transform(img)
        label = torch.tensor(LABEL_MAP[row["label"]], dtype=torch.float32)
        return img, label


# =========================
# Model
# =========================

def build_model() -> nn.Module:
    """
    Reconstruct MobileNetV3-Small with binary output (same as augmented training).
    Replace final classifier layer to output 1 logit.
    """
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, 1)
    return model


def load_model(model: nn.Module, model_path: Path, device: torch.device) -> nn.Module:
    """
    Load saved weights. Handles both:
    1. Raw state_dict
    2. Checkpoint dict with 'model_state_dict' key
    """
    if not model_path.exists():
        print(f"[ERROR] Model weights not found: {model_path}")
        sys.exit(1)

    checkpoint = torch.load(model_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        best_epoch = checkpoint.get("best_epoch", "N/A")
        best_f1    = checkpoint.get("best_val_f1", "N/A")
        print(f"Checkpoint loaded — best_epoch: {best_epoch}, best_val_f1: {best_f1}")
    else:
        # Assume plain state_dict
        state_dict = checkpoint
        print("Loaded raw state_dict from checkpoint.")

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
    Run inference on test set and return all metrics.
    """
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images).squeeze(1)
            loss = criterion(logits, labels)

            running_loss += loss.item() * labels.size(0)

            preds = (torch.sigmoid(logits) >= 0.5).float()

            all_labels.extend(labels.cpu().numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    test_loss = running_loss / total if total > 0 else 0.0
    test_acc  = correct / total if total > 0 else 0.0

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="binary", zero_division=0
    )

    clf_report = classification_report(
        all_labels, all_preds,
        target_names=["real", "fake"],
        zero_division=0,
    )

    cm = confusion_matrix(all_labels, all_preds)

    return test_loss, test_acc, precision, recall, f1, all_labels, all_preds, clf_report, cm


# =========================
# Confusion matrix plot
# =========================

def save_confusion_matrix_plot(
    cm: np.ndarray,
    save_path: Path,
    class_names: List[str] = ["real", "fake"],
) -> None:
    """Save confusion matrix as a matplotlib figure."""
    fig, ax = plt.subplots(figsize=(6, 5))

    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)

    tick_marks = range(len(class_names))
    ax.set_xticks(list(tick_marks))
    ax.set_yticks(list(tick_marks))
    ax.set_xticklabels(class_names, fontsize=12)
    ax.set_yticklabels(class_names, fontsize=12)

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
    ax.set_title(
        "Confusion Matrix\nAugmented Baseline: FF++ → Celeb-DF v2",
        fontsize=12,
    )

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Confusion matrix saved: {save_path}")


# =========================
# Save metrics
# =========================

def save_metrics(
    path: Path,
    test_df: pd.DataFrame,
    test_loss: float,
    test_acc: float,
    precision: float,
    recall: float,
    f1: float,
    clf_report: str,
    cm: np.ndarray,
) -> None:
    """Write evaluation results to a readable text file."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        f.write("Cross-Dataset Evaluation — Augmented Baseline\n")
        f.write("Train : FaceForensics++ (augmented MobileNetV3-Small)\n")
        f.write("Test  : Celeb-DF v2\n")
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
        for row in cm:
            f.write("  " + "  ".join(str(v) for v in row) + "\n")
        f.write("\n")

        # Full classification report
        f.write("Classification Report:\n")
        f.write(clf_report)
        f.write("\n")

    print(f"Metrics saved: {path}")


# =========================
# Main
# =========================

def main():
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Check paths
    if not TEST_CSV_PATH.exists():
        print(f"[ERROR] Test CSV not found: {TEST_CSV_PATH}")
        sys.exit(1)

    # Load test CSV
    test_df = pd.read_csv(TEST_CSV_PATH)
    print(f"Loaded test CSV: {TEST_CSV_PATH} ({len(test_df)} rows)")

    # Drop rows with missing critical fields
    before = len(test_df)
    test_df = test_df.dropna(subset=["image_path", "label"]).reset_index(drop=True)
    dropped = before - len(test_df)
    if dropped > 0:
        print(f"[WARN] Dropped {dropped} rows with missing image_path or label.")

    # Print class distribution
    print("Test class distribution:")
    for cls, count in test_df["label"].value_counts().items():
        print(f"  {cls}: {count}")

    # Validation transform (clean, no augmentation)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    # Dataset and dataloader
    dataset = FrameDataset(test_df, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    # Build and load model
    print(f"Loading augmented model from: {MODEL_PATH}")
    model = build_model()
    model = load_model(model, MODEL_PATH, device)

    # Loss (no pos_weight at inference — just for reporting)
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
        cm,
    ) = evaluate(model, loader, criterion, device)

    # Print to terminal
    print("\n====== Cross-Dataset Evaluation — Augmented Baseline ======")
    print(f"  Model        : mobilenetv3_baseline_augmented.pth")
    print(f"  Trained on   : FaceForensics++")
    print(f"  Evaluated on : Celeb-DF v2")
    print(f"  Test Loss    : {test_loss:.4f}")
    print(f"  Accuracy     : {test_acc:.4f}")
    print(f"  Precision    : {precision:.4f}")
    print(f"  Recall       : {recall:.4f}")
    print(f"  F1-Score     : {f1:.4f}")
    print("\nClassification Report:")
    print(clf_report)

    # Save metrics
    save_metrics(
        path=METRICS_OUT,
        test_df=test_df,
        test_loss=test_loss,
        test_acc=test_acc,
        precision=precision,
        recall=recall,
        f1=f1,
        clf_report=clf_report,
        cm=cm,
    )

    # Save confusion matrix plot
    save_confusion_matrix_plot(cm=cm, save_path=CM_PLOT_OUT)


if __name__ == "__main__":
    main()

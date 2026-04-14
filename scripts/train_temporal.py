"""
scripts/train_temporal.py

Temporal MobileNetV3-Small + LSTM training script for deepfake detection.

- Loads sequence metadata from:
    data/metadata/train_sequences.csv
    data/metadata/val_sequences.csv

- Each CSV row:
    video_path, label, sequence_length, frame_paths
  where frame_paths is '|' separated list of image paths.

- Model:
    MobileNetV3-Small (pretrained) as frame feature extractor
    + LSTM over frame features
    + simple MLP head for binary classification (real vs fake)

- Handles class imbalance via balanced downsampling of the training set.
- Saves:
    models/temporal_best.pth
    results/metrics/temporal_metrics.txt
    results/plots/temporal_loss.png
    results/plots/temporal_accuracy.png

Run:
    python scripts/train_temporal.py
"""

# =========================
# Imports and setup
# =========================

import os
import sys
import csv
import json
import time
import random
import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from torchvision import transforms
from torchvision.models import mobilenet_v3_small

from sklearn.metrics import precision_recall_fscore_support, classification_report

import matplotlib
matplotlib.use("Agg")  # For headless environments / Windows-safe
import matplotlib.pyplot as plt


# =========================
# Reproducibility utilities
# =========================

def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =========================
# Dataset definition
# =========================

class SequenceDataset(Dataset):
    """
    Dataset for sequence-level deepfake detection.

    Expects a DataFrame with columns:
        - frame_paths: '|' separated list of image paths
        - label: 'real' or 'fake'
    """

    def __init__(
        self,
        df: pd.DataFrame,
        transform: transforms.Compose,
    ):
        self.df = df.reset_index(drop=True)
        self.transform = transform

        # Map string labels to numeric
        self.label_map = {"real": 0, "fake": 1}
        if not set(self.df["label"].unique()).issubset(set(self.label_map.keys())):
            raise ValueError(f"Unexpected labels in dataset: {self.df['label'].unique()}")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]

        frame_paths_str = row["frame_paths"]
        label_str = row["label"]

        # Split '|' separated frame paths and load images
        frame_paths = frame_paths_str.split("|")

        frames = []
        for fp in frame_paths:
            fp = fp.strip()
            if not fp:
                continue
            img = Image.open(fp).convert("RGB")
            img = self.transform(img)
            frames.append(img)

        if len(frames) == 0:
            # This should not happen; if it does, raise clear error
            raise RuntimeError(f"No frames found for index {idx}, row: {row}")

        # Stack to (T, C, H, W)
        frames_tensor = torch.stack(frames, dim=0)
        label = torch.tensor(self.label_map[label_str], dtype=torch.float32)

        return frames_tensor, label


# =========================
# Temporal model definition
# =========================

class TemporalDeepfakeModel(nn.Module):
    """
    MobileNetV3-Small backbone for frame features + LSTM for temporal aggregation.
    """

    def __init__(
        self,
        backbone_name: str = "mobilenet_v3_small",
        pretrained: bool = True,
        lstm_hidden_size: int = 256,
        lstm_num_layers: int = 1,
        lstm_bidirectional: bool = False,
        dropout: float = 0.3,
    ):
        super().__init__()

        # Frame-level backbone
        if backbone_name == "mobilenet_v3_small":
            backbone = mobilenet_v3_small(pretrained=pretrained)
            feature_dim = backbone.classifier[0].in_features
            # Remove original classifier
            self.backbone = nn.Sequential(
                backbone.features,
                backbone.avgpool,
                nn.Flatten(1),
            )
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        self.feature_dim = feature_dim

        # LSTM over frame features
        self.lstm_hidden_size = lstm_hidden_size
        self.lstm_num_layers = lstm_num_layers
        self.lstm_bidirectional = lstm_bidirectional

        self.lstm = nn.LSTM(
            input_size=self.feature_dim,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            bidirectional=lstm_bidirectional,
        )

        lstm_out_dim = lstm_hidden_size * (2 if lstm_bidirectional else 1)

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(lstm_out_dim, lstm_out_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(lstm_out_dim // 2, 1),  # Binary logit
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, C, H, W)
        Returns: logits (B, 1)
        """
        b, t, c, h, w = x.shape
        x = x.view(b * t, c, h, w)

        # Extract frame features
        feats = self.backbone(x)  # (B*T, F)
        feats = feats.view(b, t, -1)  # (B, T, F)

        # LSTM
        lstm_out, _ = self.lstm(feats)  # (B, T, H)
        # Use last time-step
        last_hidden = lstm_out[:, -1, :]  # (B, H)

        logits = self.classifier(last_hidden).squeeze(1)  # (B,)
        return logits


# =========================
# Utility: balanced downsampling
# =========================

def balanced_downsample(df: pd.DataFrame, label_col: str = "label") -> pd.DataFrame:
    """
    Downsample the majority class to match the minority class.
    Assumes binary labels: 'real' and 'fake'.
    """
    real_df = df[df[label_col] == "real"]
    fake_df = df[df[label_col] == "fake"]

    n_real = len(real_df)
    n_fake = len(fake_df)

    if n_real == 0 or n_fake == 0:
        # Cannot balance if only one class exists
        return df

    if n_real == n_fake:
        return df

    if n_real > n_fake:
        real_sampled = real_df.sample(n_fake, random_state=42)
        balanced_df = pd.concat([real_sampled, fake_df], ignore_index=True)
    else:
        fake_sampled = fake_df.sample(n_real, random_state=42)
        balanced_df = pd.concat([real_df, fake_sampled], ignore_index=True)

    # Shuffle
    balanced_df = balanced_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    return balanced_df


# =========================
# Training and evaluation
# =========================

def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch in dataloader:
        sequences, labels = batch
        sequences = sequences.to(device)  # (B, T, C, H, W)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(sequences)  # (B,)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)

        preds = (torch.sigmoid(logits) >= 0.5).float()
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total if total > 0 else 0.0
    epoch_acc = correct / total if total > 0 else 0.0
    return epoch_loss, epoch_acc


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float, float, float, str]:
    """Evaluate on validation set and return metrics + classification report."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    all_labels = []
    all_preds = []

    with torch.no_grad():
        for batch in dataloader:
            sequences, labels = batch
            sequences = sequences.to(device)
            labels = labels.to(device)

            logits = model(sequences)
            loss = criterion(logits, labels)

            running_loss += loss.item() * labels.size(0)

            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()

            all_labels.extend(labels.cpu().numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    val_loss = running_loss / total if total > 0 else 0.0
    val_acc = correct / total if total > 0 else 0.0

    if len(all_labels) > 0:
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_preds, average="binary", zero_division=0
        )
        report = classification_report(
            all_labels, all_preds, target_names=["real", "fake"], zero_division=0
        )
    else:
        precision = recall = f1 = 0.0
        report = "Empty validation set."

    return val_loss, val_acc, precision, recall, f1, report


# =========================
# Plotting utilities
# =========================

def plot_curves(
    train_values: List[float],
    val_values: List[float],
    ylabel: str,
    save_path: str,
) -> None:
    """Plot training vs validation curves and save."""
    plt.figure()
    epochs = range(1, len(train_values) + 1)
    plt.plot(epochs, train_values, "bo-", label="Train")
    plt.plot(epochs, val_values, "ro-", label="Val")
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()


# =========================
# Main
# =========================

def main():
    parser = argparse.ArgumentParser(description="Train temporal MobileNetV3 + LSTM model")
    parser.add_argument("--project_root", type=str, default="F:/Synced to drive/project", help="Project root path")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=4, help="Sequence batch size")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    project_root = Path(".")

    data_dir = project_root / "data" / "metadata"
    train_csv_path = data_dir / "train_sequences.csv"
    val_csv_path = data_dir / "val_sequences.csv"

    models_dir = project_root / "models"
    metrics_dir = project_root / "results" / "metrics"
    plots_dir = project_root / "results" / "plots"

    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load CSVs
    if not train_csv_path.exists():
        print(f"Train CSV not found: {train_csv_path}")
        sys.exit(1)
    if not val_csv_path.exists():
        print(f"Val CSV not found: {val_csv_path}")
        sys.exit(1)

    train_df = pd.read_csv(train_csv_path)
    val_df = pd.read_csv(val_csv_path)

    # Balanced downsampling on training set only
    print("Original train distribution:", train_df["label"].value_counts().to_dict())
    train_df_balanced = balanced_downsample(train_df, label_col="label")
    print("Balanced train distribution:", train_df_balanced["label"].value_counts().to_dict())

    # Transforms (frame-level)
    img_size = 224
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet stats
            std=[0.229, 0.224, 0.225],
        ),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    # Datasets and dataloaders
    train_dataset = SequenceDataset(train_df_balanced, transform=train_transform)
    val_dataset = SequenceDataset(val_df, transform=val_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,  # Windows-safe
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    # Model
    model = TemporalDeepfakeModel(
        backbone_name="mobilenet_v3_small",
        pretrained=True,
        lstm_hidden_size=256,
        lstm_num_layers=1,
        lstm_bidirectional=False,
        dropout=0.3,
    ).to(device)

    # Loss and optimizer
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # Training loop
    best_val_f1 = -1.0
    best_epoch = -1
    best_state_dict = None
    best_classification_report = ""

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_precision": [],
        "val_recall": [],
        "val_f1": [],
    }

    for epoch in range(1, args.epochs + 1):
        start_time = time.time()

        train_loss, train_acc = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        val_loss, val_acc, val_precision, val_recall, val_f1, val_report = evaluate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_precision"].append(val_precision)
        history["val_recall"].append(val_recall)
        history["val_f1"].append(val_f1)

        elapsed = time.time() - start_time

        print(
            f"Epoch [{epoch}/{args.epochs}] "
            f"- {elapsed:.1f}s "
            f"- train_loss: {train_loss:.4f} "
            f"- train_acc: {train_acc:.4f} "
            f"- val_loss: {val_loss:.4f} "
            f"- val_acc: {val_acc:.4f} "
            f"- val_prec: {val_precision:.4f} "
            f"- val_rec: {val_recall:.4f} "
            f"- val_f1: {val_f1:.4f}"
        )

        # Save best model by F1
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state_dict = model.state_dict()
            best_classification_report = val_report

    # Save best model
    best_model_path = models_dir / "temporal_best.pth"
    if best_state_dict is not None:
        torch.save(
            {
                "model_state_dict": best_state_dict,
                "best_epoch": best_epoch,
                "best_val_f1": best_val_f1,
                "config": {
                    "backbone": "mobilenet_v3_small",
                    "img_size": img_size,
                    "lstm_hidden_size": 256,
                    "lstm_num_layers": 1,
                    "batch_size": args.batch_size,
                    "epochs": args.epochs,
                    "lr": args.lr,
                    "weight_decay": args.weight_decay,
                    "seed": args.seed,
                },
            },
            best_model_path,
        )
        print(f"Best model saved to: {best_model_path}")
    else:
        print("Warning: No best model state dict was saved.")

    # Save metrics to text file
    metrics_txt_path = metrics_dir / "temporal_metrics.txt"
    with open(metrics_txt_path, "w", encoding="utf-8") as f:
        f.write("Temporal MobileNetV3-Small + LSTM Training\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Best epoch: {best_epoch}\n")
        f.write(f"Best validation F1: {best_val_f1:.4f}\n\n")

        f.write("Epoch-wise metrics:\n")
        for i in range(len(history["train_loss"])):
            f.write(
                f"Epoch {i+1}: "
                f"train_loss={history['train_loss'][i]:.4f}, "
                f"train_acc={history['train_acc'][i]:.4f}, "
                f"val_loss={history['val_loss'][i]:.4f}, "
                f"val_acc={history['val_acc'][i]:.4f}, "
                f"val_precision={history['val_precision'][i]:.4f}, "
                f"val_recall={history['val_recall'][i]:.4f}, "
                f"val_f1={history['val_f1'][i]:.4f}\n"
            )

        f.write("\nBest model classification report (validation):\n")
        f.write(best_classification_report)
    print(f"Metrics saved to: {metrics_txt_path}")

    # Save curves
    loss_plot_path = plots_dir / "temporal_loss.png"
    acc_plot_path = plots_dir / "temporal_accuracy.png"

    plot_curves(history["train_loss"], history["val_loss"], "Loss", str(loss_plot_path))
    plot_curves(history["train_acc"], history["val_acc"], "Accuracy", str(acc_plot_path))

    print(f"Loss curve saved to: {loss_plot_path}")
    print(f"Accuracy curve saved to: {acc_plot_path}")


if __name__ == "__main__":
    main()

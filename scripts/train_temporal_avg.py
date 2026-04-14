from pathlib import Path
import copy
import random

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report


# =========================
# CONFIG
# =========================
PROJECT_ROOT = Path(".")
TRAIN_CSV = PROJECT_ROOT / "data" / "metadata" / "train_sequences.csv"
VAL_CSV = PROJECT_ROOT / "data" / "metadata" / "val_sequences.csv"

MODEL_SAVE_PATH = PROJECT_ROOT / "models" / "temporal_avg_best.pth"
METRICS_PATH = PROJECT_ROOT / "results" / "metrics" / "temporal_avg_metrics.txt"
LOSS_PLOT_PATH = PROJECT_ROOT / "results" / "plots" / "temporal_avg_loss.png"
ACC_PLOT_PATH = PROJECT_ROOT / "results" / "plots" / "temporal_avg_accuracy.png"

BATCH_SIZE = 4
EPOCHS = 10
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
IMAGE_SIZE = (224, 224)
NUM_WORKERS = 0
SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================
# REPRODUCIBILITY
# =========================
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =========================
# BALANCED DOWNSAMPLING
# =========================
def balanced_downsample(df: pd.DataFrame, label_col: str = "label") -> pd.DataFrame:
    real_df = df[df[label_col] == "real"]
    fake_df = df[df[label_col] == "fake"]

    n_real = len(real_df)
    n_fake = len(fake_df)

    if n_real == 0 or n_fake == 0:
        return df.copy()

    target_n = min(n_real, n_fake)

    real_sampled = real_df.sample(n=target_n, random_state=SEED)
    fake_sampled = fake_df.sample(n=target_n, random_state=SEED)

    balanced_df = pd.concat([real_sampled, fake_sampled], ignore_index=True)
    balanced_df = balanced_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    return balanced_df


# =========================
# DATASET
# =========================
class SequenceDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform
        self.label_map = {"real": 0.0, "fake": 1.0}

        if not set(self.df["label"].unique()).issubset(set(self.label_map.keys())):
            raise ValueError(f"Unexpected labels found: {self.df['label'].unique()}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        frame_paths = [p.strip() for p in row["frame_paths"].split("|") if p.strip()]
        label = torch.tensor(self.label_map[row["label"]], dtype=torch.float32)

        frames = []
        for fp in frame_paths:
            img = Image.open(fp).convert("RGB")
            if self.transform:
                img = self.transform(img)
            frames.append(img)

        if len(frames) == 0:
            raise RuntimeError(f"No frames found for row index {idx}")

        frames_tensor = torch.stack(frames, dim=0)  # [T, C, H, W]
        return frames_tensor, label


# =========================
# MODEL
# =========================
class TemporalAvgModel(nn.Module):
    def __init__(self, feature_dim: int = 576, dropout: float = 0.3):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )

    def forward(self, seq_features: torch.Tensor) -> torch.Tensor:
        """
        seq_features shape: [B, T, F]
        average across T -> [B, F]
        output logits: [B]
        """
        avg_features = seq_features.mean(dim=1)
        logits = self.classifier(avg_features).squeeze(1)
        return logits


# =========================
# FEATURE EXTRACTION
# =========================
def extract_sequence_features(backbone: nn.Module, sequences: torch.Tensor) -> torch.Tensor:
    """
    sequences: [B, T, C, H, W]
    returns:   [B, T, F]
    """
    bsz, seq_len, ch, h, w = sequences.shape
    x = sequences.view(bsz * seq_len, ch, h, w)

    with torch.no_grad():
        feats = backbone(x)  # [B*T, F]

    feats = feats.view(bsz, seq_len, -1)
    return feats


# =========================
# TRAIN / EVAL
# =========================
def train_one_epoch(model, backbone, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    all_labels = []
    all_preds = []

    for sequences, labels in dataloader:
        sequences = sequences.to(device)
        labels = labels.to(device)

        seq_features = extract_sequence_features(backbone, sequences)

        optimizer.zero_grad()
        logits = model(seq_features)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)

        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).float()

        all_labels.extend(labels.detach().cpu().numpy().tolist())
        all_preds.extend(preds.detach().cpu().numpy().tolist())

    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    return epoch_loss, epoch_acc


def evaluate(model, backbone, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for sequences, labels in dataloader:
            sequences = sequences.to(device)
            labels = labels.to(device)

            seq_features = extract_sequence_features(backbone, sequences)
            logits = model(seq_features)
            loss = criterion(logits, labels)

            running_loss += loss.item() * labels.size(0)

            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()

            all_labels.extend(labels.cpu().numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())

    val_loss = running_loss / len(dataloader.dataset)
    val_acc = accuracy_score(all_labels, all_preds)
    val_precision = precision_score(all_labels, all_preds, zero_division=0)
    val_recall = recall_score(all_labels, all_preds, zero_division=0)
    val_f1 = f1_score(all_labels, all_preds, zero_division=0)
    report = classification_report(all_labels, all_preds, target_names=["real", "fake"], zero_division=0)

    return val_loss, val_acc, val_precision, val_recall, val_f1, report


# =========================
# PLOTTING
# =========================
def plot_curves(train_values, val_values, ylabel, title, save_path: Path):
    plt.figure(figsize=(8, 5))
    epochs = range(1, len(train_values) + 1)
    plt.plot(epochs, train_values, label="Train")
    plt.plot(epochs, val_values, label="Val")
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path)
    plt.close()


# =========================
# MAIN
# =========================
def main():
    set_seed(SEED)

    MODEL_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOSS_PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ACC_PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not TRAIN_CSV.exists():
        raise FileNotFoundError(f"Train CSV not found: {TRAIN_CSV}")
    if not VAL_CSV.exists():
        raise FileNotFoundError(f"Val CSV not found: {VAL_CSV}")

    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)

    print(f"Using device: {DEVICE}")
    print("Original train distribution:", train_df["label"].value_counts().to_dict())

    train_df_balanced = balanced_downsample(train_df, label_col="label")
    print("Balanced train distribution:", train_df_balanced["label"].value_counts().to_dict())

    train_transform = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    val_transform = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    train_dataset = SequenceDataset(train_df_balanced, transform=train_transform)
    val_dataset = SequenceDataset(val_df, transform=val_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    # Pretrained MobileNetV3 feature extractor
    backbone_model = models.mobilenet_v3_small(
        weights=models.MobileNet_V3_Small_Weights.DEFAULT
    )
    backbone = nn.Sequential(
        backbone_model.features,
        backbone_model.avgpool,
        nn.Flatten(1),
    )
    backbone = backbone.to(DEVICE)
    backbone.eval()

    for param in backbone.parameters():
        param.requires_grad = False

    model = TemporalAvgModel(feature_dim=576, dropout=0.3).to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    best_val_f1 = -1.0
    best_epoch = -1
    best_state = None
    best_report = ""

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_precision": [],
        "val_recall": [],
        "val_f1": [],
    }

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(
            model=model,
            backbone=backbone,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=DEVICE,
        )

        val_loss, val_acc, val_precision, val_recall, val_f1, val_report = evaluate(
            model=model,
            backbone=backbone,
            dataloader=val_loader,
            criterion=criterion,
            device=DEVICE,
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_precision"].append(val_precision)
        history["val_recall"].append(val_recall)
        history["val_f1"].append(val_f1)

        print(f"Epoch [{epoch}/{EPOCHS}]")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")
        print(f"  Val Precision: {val_precision:.4f} | Val Recall: {val_recall:.4f} | Val F1: {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            best_report = val_report
            print("  Best model updated.")

    if best_state is not None:
        torch.save(
            {
                "model_state_dict": best_state,
                "best_epoch": best_epoch,
                "best_val_f1": best_val_f1,
                "config": {
                    "batch_size": BATCH_SIZE,
                    "epochs": EPOCHS,
                    "learning_rate": LEARNING_RATE,
                    "weight_decay": WEIGHT_DECAY,
                    "image_size": IMAGE_SIZE,
                    "seed": SEED,
                    "feature_dim": 576,
                    "model_type": "temporal_avg",
                },
            },
            MODEL_SAVE_PATH,
        )
        print(f"Best model saved to: {MODEL_SAVE_PATH}")

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        f.write("Temporal Average Feature Model Results\n")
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
        f.write(best_report)

    print(f"Metrics saved to: {METRICS_PATH}")

    plot_curves(
        history["train_loss"],
        history["val_loss"],
        ylabel="Loss",
        title="Temporal Avg Model Loss",
        save_path=LOSS_PLOT_PATH,
    )

    plot_curves(
        history["train_acc"],
        history["val_acc"],
        ylabel="Accuracy",
        title="Temporal Avg Model Accuracy",
        save_path=ACC_PLOT_PATH,
    )

    print(f"Loss curve saved to: {LOSS_PLOT_PATH}")
    print(f"Accuracy curve saved to: {ACC_PLOT_PATH}")
    print("Training complete.")


if __name__ == "__main__":
    main()
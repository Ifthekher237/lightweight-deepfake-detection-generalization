import os
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report


# ----------------------------
# CONFIG
# ----------------------------
TRAIN_CSV = Path("data/metadata/train.csv")
VAL_CSV = Path("data/metadata/val.csv")

MODEL_SAVE_PATH = Path("models/mobilenetv3_baseline.pth")
PLOT_DIR = Path("results/plots")
METRICS_DIR = Path("results/metrics")

BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 1e-4
NUM_WORKERS = 0  # keep 0 on Windows to avoid multiprocessing issues
IMAGE_SIZE = (224, 224)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------
# SETUP
# ----------------------------
PLOT_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)


# ----------------------------
# DATASET
# ----------------------------
class DeepfakeFrameDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.df = pd.read_csv(csv_file)
        self.transform = transform
        self.label_map = {"real": 0, "fake": 1}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_path = row["image_path"]
        label = self.label_map[row["label"]]

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.float32)


train_transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])


train_dataset = DeepfakeFrameDataset(TRAIN_CSV, transform=train_transform)
val_dataset = DeepfakeFrameDataset(VAL_CSV, transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)


# ----------------------------
# MODEL
# ----------------------------
model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)

in_features = model.classifier[3].in_features
model.classifier[3] = nn.Linear(in_features, 1)

model = model.to(DEVICE)

# class imbalance handling
train_df = pd.read_csv(TRAIN_CSV)
num_real = (train_df["label"] == "real").sum()
num_fake = (train_df["label"] == "fake").sum()
pos_weight = torch.tensor([num_real / num_fake], dtype=torch.float32).to(DEVICE)

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)


# ----------------------------
# TRAIN / EVAL FUNCTIONS
# ----------------------------
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    all_labels = []
    all_preds = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device).unsqueeze(1)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        probs = torch.sigmoid(outputs)
        preds = (probs >= 0.5).float()

        all_labels.extend(labels.cpu().numpy().flatten())
        all_preds.extend(preds.cpu().numpy().flatten())

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    return epoch_loss, epoch_acc


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device).unsqueeze(1)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            probs = torch.sigmoid(outputs)
            preds = (probs >= 0.5).float()

            all_labels.extend(labels.cpu().numpy().flatten())
            all_preds.extend(preds.cpu().numpy().flatten())

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    epoch_precision = precision_score(all_labels, all_preds, zero_division=0)
    epoch_recall = recall_score(all_labels, all_preds, zero_division=0)
    epoch_f1 = f1_score(all_labels, all_preds, zero_division=0)

    return epoch_loss, epoch_acc, epoch_precision, epoch_recall, epoch_f1, all_labels, all_preds


# ----------------------------
# TRAINING LOOP
# ----------------------------
history = {
    "train_loss": [],
    "train_acc": [],
    "val_loss": [],
    "val_acc": [],
    "val_precision": [],
    "val_recall": [],
    "val_f1": []
}

best_val_f1 = 0.0

print(f"Using device: {DEVICE}")
print(f"Train samples: {len(train_dataset)}")
print(f"Val samples: {len(val_dataset)}")

for epoch in range(EPOCHS):
    train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
    val_loss, val_acc, val_precision, val_recall, val_f1, val_labels, val_preds = evaluate(
        model, val_loader, criterion, DEVICE
    )

    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)
    history["val_precision"].append(val_precision)
    history["val_recall"].append(val_recall)
    history["val_f1"].append(val_f1)

    print(f"Epoch [{epoch+1}/{EPOCHS}]")
    print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
    print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")
    print(f"  Val Precision: {val_precision:.4f} | Val Recall: {val_recall:.4f} | Val F1: {val_f1:.4f}")

    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print(f"  Best model saved to {MODEL_SAVE_PATH}")

# ----------------------------
# SAVE METRICS
# ----------------------------
metrics_path = METRICS_DIR / "mobilenetv3_baseline_metrics.txt"
with open(metrics_path, "w", encoding="utf-8") as f:
    f.write("MobileNetV3 Baseline Results\n")
    f.write(f"Best Validation F1: {best_val_f1:.4f}\n")
    f.write(f"Final Validation Accuracy: {history['val_acc'][-1]:.4f}\n")
    f.write(f"Final Validation Precision: {history['val_precision'][-1]:.4f}\n")
    f.write(f"Final Validation Recall: {history['val_recall'][-1]:.4f}\n")
    f.write(f"Final Validation F1: {history['val_f1'][-1]:.4f}\n\n")
    f.write("Classification Report (final epoch)\n")
    f.write(classification_report(val_labels, val_preds, digits=4))

print(f"Metrics saved to {metrics_path}")

# ----------------------------
# PLOTS
# ----------------------------
plt.figure(figsize=(8, 5))
plt.plot(history["train_loss"], label="Train Loss")
plt.plot(history["val_loss"], label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("MobileNetV3 Baseline Loss")
plt.legend()
plt.tight_layout()
plt.savefig(PLOT_DIR / "mobilenetv3_baseline_loss.png")
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(history["train_acc"], label="Train Accuracy")
plt.plot(history["val_acc"], label="Val Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("MobileNetV3 Baseline Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig(PLOT_DIR / "mobilenetv3_baseline_accuracy.png")
plt.close()

print("Plots saved.")
print("Training complete.")
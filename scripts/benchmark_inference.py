"""
scripts/benchmark_inference.py

Inference efficiency benchmark for the augmented MobileNetV3-Small deepfake detector.

Measures:
    - Average inference time per frame (ms)
    - Total inference time (s)
    - Frames per second (FPS)
    - Model file size (MB)
    - Total and trainable parameter count

Loads:
    models/mobilenetv3_baseline_augmented.pth
    data/metadata/celebdf_test_frames.csv (200 sample frames)

Saves:
    results/metrics/inference_benchmark.txt

Run:
    python scripts/benchmark_inference.py
"""

# =========================
# Imports
# =========================

import os
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights


# =========================
# Config
# =========================

PROJECT_ROOT   = Path(".")
MODEL_PATH     = PROJECT_ROOT / "models" / "mobilenetv3_baseline_augmented.pth"
TEST_CSV_PATH  = PROJECT_ROOT / "data" / "metadata" / "celebdf_test_frames.csv"
BENCHMARK_OUT  = PROJECT_ROOT / "results" / "metrics" / "inference_benchmark.txt"

IMG_SIZE       = 224
SAMPLE_FRAMES  = 200
WARMUP_ITERS   = 10
BATCH_SIZE     = 1  # Frame-by-frame inference


# =========================
# Model
# =========================

def build_model() -> nn.Module:
    """Reconstruct exact augmented baseline architecture: MobileNetV3-Small, binary output."""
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
        print(f"[ERROR] Model file not found: {model_path}")
        sys.exit(1)

    checkpoint = torch.load(model_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        best_epoch = checkpoint.get("best_epoch", "N/A")
        best_f1    = checkpoint.get("best_val_f1", "N/A")
        print(f"  Checkpoint type  : dict with model_state_dict")
        print(f"  Best epoch       : {best_epoch}")
        print(f"  Best val F1      : {best_f1}")
    else:
        state_dict = checkpoint
        print(f"  Checkpoint type  : raw state_dict")

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


# =========================
# Parameter counting
# =========================

def count_parameters(model: nn.Module):
    """Return total and trainable parameter counts."""
    total      = sum(p.numel() for p in model.parameters())
    trainable  = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# =========================
# Frame loading
# =========================

def load_sample_frames(
    csv_path: Path,
    n: int,
    transform: transforms.Compose,
) -> List[torch.Tensor]:
    """
    Load n sample frames from the test CSV.
    Returns a list of tensors ready for batch-1 inference.
    """
    if not csv_path.exists():
        print(f"[ERROR] Test CSV not found: {csv_path}")
        sys.exit(1)

    df = pd.read_csv(csv_path).dropna(subset=["image_path"]).reset_index(drop=True)

    if len(df) == 0:
        print("[ERROR] Test CSV is empty after dropping missing paths.")
        sys.exit(1)

    # Sample up to n rows (reproducible)
    sample_df = df.sample(min(n, len(df)), random_state=42).reset_index(drop=True)

    tensors = []
    skipped = 0
    for _, row in sample_df.iterrows():
        fp = row["image_path"]
        try:
            img = Image.open(fp).convert("RGB")
            t = transform(img)          # (C, H, W)
            t = t.unsqueeze(0)          # (1, C, H, W)
            tensors.append(t)
        except Exception:
            skipped += 1

    if skipped > 0:
        print(f"[WARN] Skipped {skipped} frames that could not be loaded.")

    print(f"  Frames loaded    : {len(tensors)} / {len(sample_df)} sampled")
    return tensors


# =========================
# Benchmark
# =========================

def run_benchmark(
    model: nn.Module,
    tensors: List[torch.Tensor],
    device: torch.device,
    warmup: int,
) -> dict:
    """
    Run frame-by-frame inference timing benchmark.
    Skips first `warmup` iterations.
    Returns a dict of benchmark metrics.
    """
    model.eval()
    timings = []

    total_frames = len(tensors)

    with torch.no_grad():
        for i, t in enumerate(tensors):
            t = t.to(device)

            start = time.perf_counter()
            _ = model(t)
            end = time.perf_counter()

            elapsed_ms = (end - start) * 1000.0

            if i >= warmup:
                timings.append(elapsed_ms)

    timings = np.array(timings)

    avg_ms       = float(np.mean(timings))
    std_ms       = float(np.std(timings))
    min_ms       = float(np.min(timings))
    max_ms       = float(np.max(timings))
    total_s      = float(np.sum(timings)) / 1000.0
    fps          = 1000.0 / avg_ms if avg_ms > 0 else 0.0
    benchmarked  = len(timings)

    return {
        "total_frames_loaded": total_frames,
        "warmup_iters": warmup,
        "benchmarked_frames": benchmarked,
        "avg_ms": avg_ms,
        "std_ms": std_ms,
        "min_ms": min_ms,
        "max_ms": max_ms,
        "total_s": total_s,
        "fps": fps,
    }


# =========================
# Save report
# =========================

def save_report(
    path: Path,
    device: torch.device,
    model_path: Path,
    total_params: int,
    trainable_params: int,
    model_size_mb: float,
    benchmark: dict,
) -> None:
    """Write a clean benchmark report suitable for research paper appendix."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        f.write("Inference Efficiency Benchmark\n")
        f.write("Model: MobileNetV3-Small (Augmented Baseline)\n")
        f.write("=" * 55 + "\n\n")

        # Device info
        f.write("Device Info:\n")
        f.write(f"  Benchmark device  : {str(device).upper()}\n")
        f.write(f"  PyTorch version   : {torch.__version__}\n")
        if device.type == "cuda":
            f.write(f"  GPU name          : {torch.cuda.get_device_name(0)}\n")
            f.write(f"  CUDA version      : {torch.version.cuda}\n")
        f.write("\n")

        # Model info
        f.write("Model Info:\n")
        f.write(f"  Checkpoint        : {model_path}\n")
        f.write(f"  File size         : {model_size_mb:.2f} MB\n")
        f.write(f"  Total parameters  : {total_params:,}\n")
        f.write(f"  Trainable params  : {trainable_params:,}\n")
        f.write(f"  Input size        : 1 x 3 x {IMG_SIZE} x {IMG_SIZE}\n")
        f.write(f"  Batch size        : {BATCH_SIZE} (frame-by-frame)\n")
        f.write("\n")

        # Benchmark settings
        f.write("Benchmark Settings:\n")
        f.write(f"  Total frames loaded  : {benchmark['total_frames_loaded']}\n")
        f.write(f"  Warmup iterations    : {benchmark['warmup_iters']}\n")
        f.write(f"  Benchmarked frames   : {benchmark['benchmarked_frames']}\n")
        f.write(f"  Timing method        : time.perf_counter()\n")
        f.write(f"  Gradient             : disabled (torch.no_grad)\n")
        f.write("\n")

        # Results
        f.write("Benchmark Results:\n")
        f.write(f"  Avg inference time   : {benchmark['avg_ms']:.3f} ms/frame\n")
        f.write(f"  Std deviation        : {benchmark['std_ms']:.3f} ms\n")
        f.write(f"  Min inference time   : {benchmark['min_ms']:.3f} ms\n")
        f.write(f"  Max inference time   : {benchmark['max_ms']:.3f} ms\n")
        f.write(f"  Total inference time : {benchmark['total_s']:.3f} s\n")
        f.write(f"  Frames per second    : {benchmark['fps']:.2f} FPS\n")
        f.write("\n")

        # Paper-ready summary line
        f.write("Paper-Ready Summary:\n")
        f.write(
            f"  MobileNetV3-Small achieved {benchmark['avg_ms']:.1f} ms/frame "
            f"({benchmark['fps']:.1f} FPS) on {str(device).upper()} "
            f"with a model size of {model_size_mb:.1f} MB "
            f"and {trainable_params:,} trainable parameters.\n"
        )

    print(f"Benchmark report saved: {path}")


# =========================
# Main
# =========================

def main():
    print("\n=== Inference Efficiency Benchmark ===\n")

    # Device: use CPU by default for realistic edge deployment numbers
    if torch.cuda.is_available():
        print("[INFO] GPU detected but benchmarking on CPU (edge deployment target).")
        print(f"       GPU available: {torch.cuda.get_device_name(0)}")
    device = torch.device("cpu")
    print(f"  Benchmark device : {device}\n")

    # Build and load model
    print("Loading model...")
    model = build_model()
    model = load_model(model, MODEL_PATH, device)

    # Model metadata
    total_params, trainable_params = count_parameters(model)
    model_size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)

    print(f"  Total parameters : {total_params:,}")
    print(f"  Trainable params : {trainable_params:,}")
    print(f"  Model file size  : {model_size_mb:.2f} MB\n")

    # Preprocessing transform (same as training normalization)
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    # Load sample frames
    print(f"Loading {SAMPLE_FRAMES} sample frames from: {TEST_CSV_PATH}")
    tensors = load_sample_frames(TEST_CSV_PATH, SAMPLE_FRAMES, transform)

    if len(tensors) == 0:
        print("[ERROR] No frames could be loaded. Aborting benchmark.")
        sys.exit(1)

    # Run benchmark
    print(f"\nRunning benchmark (warmup={WARMUP_ITERS} frames)...")
    benchmark = run_benchmark(model, tensors, device, warmup=WARMUP_ITERS)

    # Print summary to terminal
    print("\n========== Benchmark Results ==========")
    print(f"  Benchmarked frames   : {benchmark['benchmarked_frames']}")
    print(f"  Avg inference time   : {benchmark['avg_ms']:.3f} ms/frame")
    print(f"  Std deviation        : {benchmark['std_ms']:.3f} ms")
    print(f"  Min / Max            : {benchmark['min_ms']:.3f} ms / {benchmark['max_ms']:.3f} ms")
    print(f"  Total inference time : {benchmark['total_s']:.3f} s")
    print(f"  Frames per second    : {benchmark['fps']:.2f} FPS")
    print(f"  Model size           : {model_size_mb:.2f} MB")
    print(f"  Trainable params     : {trainable_params:,}")
    print("========================================\n")

    # Save report
    save_report(
        path=BENCHMARK_OUT,
        device=device,
        model_path=MODEL_PATH,
        total_params=total_params,
        trainable_params=trainable_params,
        model_size_mb=model_size_mb,
        benchmark=benchmark,
    )


if __name__ == "__main__":
    main()

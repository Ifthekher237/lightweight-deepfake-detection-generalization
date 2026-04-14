"""
scripts/webcam_demo.py

Real-time deepfake detection demo — MobileNetV3-Small.
Choose: Live Webcam  OR  Saved Video File

Controls:
    q  -> quit
    p  -> pause / resume (video mode only)

Run:
    python scripts/webcam_demo.py
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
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
TEST_VIDEO_DIR = Path(r"F:\Synced to drive\DeepFake Project\sample_data")

IMG_SIZE       = 224
THRESHOLD      = 0.5
NORM_MEAN      = [0.485, 0.456, 0.406]
NORM_STD       = [0.229, 0.224, 0.225]

COLOR_REAL     = (0, 200, 0)
COLOR_FAKE     = (0, 0, 220)
COLOR_INFO     = (220, 220, 220)
COLOR_PAUSE    = (0, 215, 255)
FONT           = cv2.FONT_HERSHEY_SIMPLEX
VIDEO_EXTS     = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".webm"}


# =========================
# Model
# =========================

def build_model():
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, 1)
    return model


def load_model(model, path, device):
    if not path.exists():
        print(f"[ERROR] Model not found: {path}")
        sys.exit(1)
    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Checkpoint loaded — epoch: {ckpt.get('best_epoch','N/A')}, "
              f"F1: {ckpt.get('best_val_f1','N/A')}")
    else:
        model.load_state_dict(ckpt)
        print("Raw state_dict loaded.")
    model.to(device).eval()
    return model


# =========================
# Inference
# =========================

TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(NORM_MEAN, NORM_STD),
])


def predict(model, frame_bgr, device):
    rgb    = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    tensor = TRANSFORM(Image.fromarray(rgb)).unsqueeze(0).to(device)
    with torch.no_grad():
        prob = torch.sigmoid(model(tensor).squeeze()).item()
    if prob >= THRESHOLD:
        return "FAKE", prob
    return "REAL", 1.0 - prob


# =========================
# Overlay
# =========================

def draw_overlay(frame, label, conf, fps, source, paused=False):
    color = COLOR_REAL if label == "REAL" else COLOR_FAKE
    h, w  = frame.shape[:2]

    # Scale overlay box relative to frame size
    box_w = min(310, w - 10)
    box_h = 120

    bg = frame.copy()
    cv2.rectangle(bg, (5, 5), (box_w, box_h), (20, 20, 20), -1)
    frame = cv2.addWeighted(bg, 0.5, frame, 0.5, 0)

    cv2.putText(frame, f"Prediction : {label}",    (15, 33),  FONT, 0.68, color,      2, cv2.LINE_AA)
    cv2.putText(frame, f"Confidence : {conf*100:.1f}%", (15, 60),  FONT, 0.68, color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"FPS        : {fps:.1f}",  (15, 87),  FONT, 0.68, COLOR_INFO, 2, cv2.LINE_AA)
    cv2.putText(frame, f"Source: {source}",        (15, 113), FONT, 0.52, COLOR_INFO, 1, cv2.LINE_AA)

    if paused:
        cv2.putText(frame, "PAUSED  [P] to resume",
                    (w // 2 - 130, h - 15), FONT, 0.65, COLOR_PAUSE, 2, cv2.LINE_AA)
    return frame


# =========================
# Source selector
# =========================

def list_videos(folder):
    if not folder.exists():
        return []
    return sorted(f for f in folder.iterdir() if f.suffix.lower() in VIDEO_EXTS)


def choose_source():
    print("\n" + "=" * 48)
    print("  Deepfake Detection Demo")
    print("=" * 48)
    print("  [1]  Live Webcam")
    print("  [2]  Saved Video File")
    print()

    while True:
        c = input("  Choose (1 or 2): ").strip()
        if c in ("1", "2"):
            break
        print("  Enter 1 or 2.")

    if c == "1":
        return 0, "Webcam", False

    # Video file
    videos = list_videos(TEST_VIDEO_DIR)
    print(f"\n  Folder: {TEST_VIDEO_DIR}")

    if not videos:
        print("  No videos found. Enter full path manually.")
        path = input("  Path: ").strip().strip('"')
        if not Path(path).exists():
            print(f"  [ERROR] Not found: {path}")
            sys.exit(1)
        return path, Path(path).name, True

    print()
    for i, v in enumerate(videos, 1):
        mb = v.stat().st_size / (1024 * 1024)
        print(f"  [{i}]  {v.name}  ({mb:.1f} MB)")
    print("  [0]  Enter path manually\n")

    while True:
        try:
            sel = int(input(f"  Select (0-{len(videos)}): ").strip())
            if sel == 0:
                path = input("  Full path: ").strip().strip('"')
                if not Path(path).exists():
                    print(f"  [ERROR] Not found: {path}")
                    sys.exit(1)
                return path, Path(path).name, True
            elif 1 <= sel <= len(videos):
                v = videos[sel - 1]
                print(f"  Selected: {v.name}")
                return str(v), v.name, True
            print(f"  Enter 0-{len(videos)}.")
        except ValueError:
            print("  Enter a number.")


# =========================
# Main loop
# =========================

def run(cap, model, device, source_label, is_video):
    # -------------------------------------------------
    # FIX 1: compute correct frame delay from video FPS
    # -------------------------------------------------
    if is_video:
        vid_fps    = cap.get(cv2.CAP_PROP_FPS)
        vid_fps    = vid_fps if vid_fps > 0 else 25.0
        frame_delay = max(1, int(1000 / vid_fps))  # ms per frame
        total      = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w          = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h          = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"  Video: {w}x{h} @ {vid_fps:.1f} FPS | {total} frames | "
              f"{total/vid_fps:.1f}s")
    else:
        frame_delay = 1  # webcam: as fast as possible

    print("  Controls: [Q] Quit", "  [P] Pause/Resume" if is_video else "")

    # -------------------------------------------------
    # FIX 2: resizable window so nothing gets cut off
    # -------------------------------------------------
    win = "Deepfake Detection — Q to Quit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 800, 600)

    fps    = 0.0
    t_prev = time.perf_counter()
    paused = False

    while True:
        if paused:
            key = cv2.waitKey(100) & 0xFF
            if key == ord("q"):
                break
            if key == ord("p"):
                paused = False
            continue

        ret, frame = cap.read()
        if not ret:
            print("  End of stream." if is_video else "  [WARN] Frame read failed.")
            break

        label, conf = predict(model, frame, device)

        t_now  = time.perf_counter()
        fps    = 1.0 / max(t_now - t_prev, 1e-6)
        t_prev = t_now

        frame = draw_overlay(frame, label, conf, fps, source_label, paused)
        cv2.imshow(win, frame)

        key = cv2.waitKey(frame_delay) & 0xFF
        if key == ord("q"):
            break
        if key == ord("p") and is_video:
            paused = True
            print("  Paused.")

    cap.release()
    cv2.destroyAllWindows()


def main():
    source, label, is_video = choose_source()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device : {device}")
    print(f"  Model  : {MODEL_PATH}")

    model = load_model(build_model(), MODEL_PATH, device)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"  [ERROR] Cannot open source: {source}")
        sys.exit(1)

    if not is_video:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    run(cap, model, device, label, is_video)


if __name__ == "__main__":
    main()

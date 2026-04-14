"""
scripts/prepare_celebdf_test.py

Prepare Celeb-DF v2 as a cross-dataset TEST set for deepfake detection.

- Reads raw videos from: data/raw/Celeb-DF-v2/
    - Celeb-real      -> real
    - YouTube-real    -> real
    - Celeb-synthesis -> fake

- If List_of_testing_videos.txt exists, restrict to listed test videos.
- Extracts frames using OpenCV:
    - Every 10th frame
    - Max 30 frames per video
    - Resized to 224x224

- Saves processed frames to:
    - data/processed/real/celebdf/<video_name>/
    - data/processed/fake/celebdf/<video_name>/

- Saves metadata CSV:
    - data/metadata/celebdf_test_frames.csv

  Columns:
    - dataset
    - video_path
    - label
    - frame_index
    - image_path
    - width
    - height

- Saves summary text:
    - data/metadata/celebdf_test_summary.txt

Run:
    python scripts/prepare_celebdf_test.py
"""

# =========================
# Imports and setup
# =========================

import os
import sys
import cv2
import csv
from pathlib import Path
from typing import Dict, List, Tuple, Set

import pandas as pd


# =========================
# Config
# =========================

DATASET_NAME = "celebdf"
IMG_SIZE = (224, 224)
FRAME_STRIDE = 10
MAX_FRAMES_PER_VIDEO = 30
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


# =========================
# Helpers
# =========================

def load_test_list(test_list_path: Path) -> Set[str]:
    """
    Load List_of_testing_videos.txt if available.

    The file may contain:
    - plain video file names (e.g., Celeb-real/123.mp4)
    - or tab/space-separated with labels/paths.

    This function extracts a set of video file names (basename).
    """
    test_videos = set()
    if not test_list_path.exists():
        return test_videos

    try:
        with test_list_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # Split on whitespace or comma if present
                parts = line.replace(",", " ").split()
                # Use last token as path or name
                candidate = parts[-1]
                # Get just the filename
                name = Path(candidate).name
                test_videos.add(name)
    except Exception as e:
        print(f"[WARN] Failed to parse test list ({test_list_path}): {e}")
        return set()

    return test_videos


def iter_video_files(root: Path) -> List[Path]:
    """
    Recursively iterate all video files under root
    with allowed extensions.
    """
    if not root.exists():
        return []
    videos = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
            videos.append(p)
    return videos


def process_video(
    video_path: Path,
    out_dir: Path,
    label: str,
    meta_rows: List[Dict],
) -> Tuple[int, int]:
    """
    Extract frames from a single video and save metadata.

    Returns:
        (num_frames_extracted, frame_width)
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[WARN] Cannot open video: {video_path}")
        return 0, 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frame_count = 0
    saved_count = 0

    # Strip extension for folder-based naming
    vid_name = video_path.stem

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % FRAME_STRIDE == 0:
            if saved_count >= MAX_FRAMES_PER_VIDEO:
                break

            # Resize
            resized = cv2.resize(frame, IMG_SIZE, interpolation=cv2.INTER_AREA)

            # Build output filename
            img_name = f"{vid_name}_frame_{frame_count:06d}.jpg"
            img_path = out_dir / img_name

            # Save image (BGR to BGR is fine for writing)
            cv2.imwrite(str(img_path), resized)

            meta_rows.append({
                "dataset": DATASET_NAME,
                "video_path": str(video_path.as_posix()),
                "label": label,
                "frame_index": frame_count,
                "image_path": str(img_path.as_posix()),
                "width": IMG_SIZE[0],
                "height": IMG_SIZE[1],
            })

            saved_count += 1

        frame_count += 1

    cap.release()
    return saved_count, frame_width


# =========================
# Main
# =========================

def main():
    project_root = Path(".").resolve()

    raw_root = project_root / "data" / "raw" / "Celeb-DF-v2"
    processed_root = project_root / "data" / "processed"
    metadata_root = project_root / "data" / "metadata"

    # Ensure metadata directory exists
    metadata_root.mkdir(parents=True, exist_ok=True)

    # Input subfolders
    celeb_real_dir = raw_root / "Celeb-real"
    youtube_real_dir = raw_root / "YouTube-real"
    celeb_syn_dir = raw_root / "Celeb-synthesis"
    test_list_path = raw_root / "List_of_testing_videos.txt"

    # Output subfolders
    real_out_root = processed_root / "real" / DATASET_NAME
    fake_out_root = processed_root / "fake" / DATASET_NAME

    # Load test list if available
    test_videos = load_test_list(test_list_path)
    if test_videos:
        print(f"[INFO] Loaded {len(test_videos)} entries from test list.")
    else:
        print("[INFO] No valid test list found or failed to parse; using all videos.")

    meta_rows: List[Dict] = []

    real_video_count = 0
    fake_video_count = 0
    real_frame_count = 0
    fake_frame_count = 0

    # -------------------------
    # Process real videos
    # -------------------------
    print("[INFO] Processing REAL videos...")

    for real_dir in [celeb_real_dir, youtube_real_dir]:
        if not real_dir.exists():
            print(f"[WARN] Real folder not found, skipping: {real_dir}")
            continue

        videos = iter_video_files(real_dir)
        print(f"[INFO] Found {len(videos)} real videos in {real_dir}")

        for vid in videos:
            # Filter by test list if available
            if test_videos and vid.name not in test_videos:
                continue

            out_dir = real_out_root / vid.parent.name / vid.stem
            frames_extracted, _ = process_video(
                video_path=vid,
                out_dir=out_dir,
                label="real",
                meta_rows=meta_rows,
            )

            if frames_extracted > 0:
                real_video_count += 1
                real_frame_count += frames_extracted

    # -------------------------
    # Process fake videos
    # -------------------------
    print("[INFO] Processing FAKE videos...")

    if not celeb_syn_dir.exists():
        print(f"[WARN] Fake folder not found, skipping: {celeb_syn_dir}")
    else:
        videos = iter_video_files(celeb_syn_dir)
        print(f"[INFO] Found {len(videos)} fake videos in {celeb_syn_dir}")

        for vid in videos:
            # Filter by test list if available
            if test_videos and vid.name not in test_videos:
                continue

            out_dir = fake_out_root / vid.parent.name / vid.stem
            frames_extracted, _ = process_video(
                video_path=vid,
                out_dir=out_dir,
                label="fake",
                meta_rows=meta_rows,
            )

            if frames_extracted > 0:
                fake_video_count += 1
                fake_frame_count += frames_extracted

    # -------------------------
    # Save metadata CSV
    # -------------------------
    meta_csv_path = metadata_root / "celebdf_test_frames.csv"
    if meta_rows:
        df = pd.DataFrame(meta_rows, columns=[
            "dataset",
            "video_path",
            "label",
            "frame_index",
            "image_path",
            "width",
            "height",
        ])
        df.to_csv(meta_csv_path, index=False)
        print(f"[INFO] Saved metadata CSV: {meta_csv_path} ({len(df)} rows)")
    else:
        print("[WARN] No frames extracted; metadata CSV not created.")
        # Still write an empty file with header for compatibility
        df = pd.DataFrame(columns=[
            "dataset",
            "video_path",
            "label",
            "frame_index",
            "image_path",
            "width",
            "height",
        ])
        df.to_csv(meta_csv_path, index=False)
        print(f"[INFO] Saved empty metadata CSV: {meta_csv_path}")

    # -------------------------
    # Save summary
    # -------------------------
    summary_path = metadata_root / "celebdf_test_summary.txt"
    with summary_path.open("w", encoding="utf-8") as f:
        f.write("Celeb-DF v2 Test Set Preparation Summary\n")
        f.write("========================================\n\n")
        f.write(f"Raw root: {raw_root.as_posix()}\n")
        f.write(f"Processed root: {processed_root.as_posix()}\n\n")

        f.write("Video counts:\n")
        f.write(f"  Real videos processed: {real_video_count}\n")
        f.write(f"  Fake videos processed: {fake_video_count}\n\n")

        f.write("Frame counts (after stride and max frame cap):\n")
        f.write(f"  Real frames extracted: {real_frame_count}\n")
        f.write(f"  Fake frames extracted: {fake_frame_count}\n\n")

        f.write(f"Metadata CSV: {meta_csv_path.as_posix()}\n")

        if test_videos:
            f.write("\nTest list was used to restrict videos.\n")
            f.write(f"Test list path: {test_list_path.as_posix()}\n")
            f.write(f"Number of entries in test list: {len(test_videos)}\n")
        else:
            f.write("\nNo valid test list used; all available videos were considered.\n")

    print(f"[INFO] Summary saved: {summary_path}")
    print("\n[INFO] Done.")
    print(f"Real videos: {real_video_count}, Fake videos: {fake_video_count}")
    print(f"Real frames: {real_frame_count}, Fake frames: {fake_frame_count}")


if __name__ == "__main__":
    main()

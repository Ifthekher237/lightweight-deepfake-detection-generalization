import os
import cv2
import csv
from pathlib import Path

# ----------------------------
# CONFIG
# ----------------------------
RAW_ROOT = Path("data/raw")
PROCESSED_ROOT = Path("data/processed")
METADATA_ROOT = Path("data/metadata")

DATASETS = {
    "ffpp": {
        "real_dirs": [
            RAW_ROOT / "FaceForensics++" / "original_sequences" / "youtube" / "c23" / "videos",
        ],
        "fake_dirs": [
            RAW_ROOT / "FaceForensics++" / "manipulated_sequences" / "Deepfakes" / "c23" / "videos",
            RAW_ROOT / "FaceForensics++" / "manipulated_sequences" / "FaceSwap" / "c23" / "videos",
            RAW_ROOT / "FaceForensics++" / "manipulated_sequences" / "Face2Face" / "c23" / "videos",
        ],
    },
}

FRAME_EVERY_N = 10
MAX_FRAMES_PER_VIDEO = 30
RESIZE_TO = (224, 224)
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def ensure_dirs():
    (PROCESSED_ROOT / "real").mkdir(parents=True, exist_ok=True)
    (PROCESSED_ROOT / "fake").mkdir(parents=True, exist_ok=True)
    METADATA_ROOT.mkdir(parents=True, exist_ok=True)


def is_video_file(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_EXTENSIONS


def collect_videos(directories):
    videos = []
    for d in directories:
        if d.exists():
            for p in d.rglob("*"):
                if p.is_file() and is_video_file(p):
                    videos.append(p)
    return sorted(videos)


def extract_from_video(video_path: Path, label: str, dataset_name: str, writer):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[WARN] Could not open: {video_path}")
        return 0

    total_saved = 0
    frame_idx = 0
    video_stem = video_path.stem

    out_dir = PROCESSED_ROOT / label / dataset_name / video_stem
    out_dir.mkdir(parents=True, exist_ok=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % FRAME_EVERY_N == 0:
            resized = cv2.resize(frame, RESIZE_TO)
            out_name = f"{video_stem}_frame_{frame_idx:05d}.jpg"
            out_path = out_dir / out_name
            cv2.imwrite(str(out_path), resized)

            writer.writerow([
                dataset_name,
                str(video_path),
                label,
                frame_idx,
                str(out_path),
                RESIZE_TO[0],
                RESIZE_TO[1]
            ])

            total_saved += 1
            if total_saved >= MAX_FRAMES_PER_VIDEO:
                break

        frame_idx += 1

    cap.release()
    return total_saved


def process_dataset(dataset_name, dataset_info):
    real_videos = collect_videos(dataset_info["real_dirs"])
    fake_videos = collect_videos(dataset_info["fake_dirs"])

    metadata_csv = METADATA_ROOT / f"{dataset_name}_frames.csv"
    summary_txt = METADATA_ROOT / f"{dataset_name}_summary.txt"

    total_real_frames = 0
    total_fake_frames = 0

    with open(metadata_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "dataset",
            "video_path",
            "label",
            "frame_index",
            "image_path",
            "width",
            "height"
        ])

        for vp in real_videos:
            total_real_frames += extract_from_video(vp, "real", dataset_name, writer)

        for vp in fake_videos:
            total_fake_frames += extract_from_video(vp, "fake", dataset_name, writer)

    with open(summary_txt, "w", encoding="utf-8") as f:
        f.write(f"Dataset: {dataset_name}\n")
        f.write(f"Real videos: {len(real_videos)}\n")
        f.write(f"Fake videos: {len(fake_videos)}\n")
        f.write(f"Extracted real frames: {total_real_frames}\n")
        f.write(f"Extracted fake frames: {total_fake_frames}\n")
        f.write(f"Frame sampling: every {FRAME_EVERY_N} frames\n")
        f.write(f"Max frames per video: {MAX_FRAMES_PER_VIDEO}\n")
        f.write(f"Resize: {RESIZE_TO}\n")

    print(f"[DONE] {dataset_name}")
    print(f"Real videos: {len(real_videos)}, Fake videos: {len(fake_videos)}")
    print(f"Real frames: {total_real_frames}, Fake frames: {total_fake_frames}")


if __name__ == "__main__":
    ensure_dirs()
    for dataset_name, dataset_info in DATASETS.items():
        process_dataset(dataset_name, dataset_info)
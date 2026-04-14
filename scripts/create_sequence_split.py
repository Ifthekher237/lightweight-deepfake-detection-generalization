import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

METADATA_ROOT = Path("data/metadata")
INPUT_CSV = METADATA_ROOT / "ffpp_frames.csv"

TRAIN_OUT = METADATA_ROOT / "train_sequences.csv"
VAL_OUT = METADATA_ROOT / "val_sequences.csv"

SEQ_LEN = 5
STRIDE = 5
RANDOM_STATE = 42

df = pd.read_csv(INPUT_CSV)

# Sort properly
df = df.sort_values(["video_path", "frame_index"]).reset_index(drop=True)

# Build one record per video
video_records = []
for (video_path, label), group in df.groupby(["video_path", "label"]):
    frame_paths = group["image_path"].tolist()
    video_records.append({
        "video_path": video_path,
        "label": label,
        "frame_paths": frame_paths
    })

video_df = pd.DataFrame(video_records)

# Split at video level
train_videos, val_videos = train_test_split(
    video_df,
    test_size=0.2,
    stratify=video_df["label"],
    random_state=RANDOM_STATE
)

def make_sequences(video_subset, seq_len=5, stride=5):
    rows = []
    for _, row in video_subset.iterrows():
        frames = row["frame_paths"]
        label = row["label"]
        video_path = row["video_path"]

        if len(frames) < seq_len:
            continue

        for start in range(0, len(frames) - seq_len + 1, stride):
            seq = frames[start:start + seq_len]
            rows.append({
                "video_path": video_path,
                "label": label,
                "sequence_length": len(seq),
                "frame_paths": "|".join(seq)
            })
    return pd.DataFrame(rows)

train_seq_df = make_sequences(train_videos, seq_len=SEQ_LEN, stride=STRIDE)
val_seq_df = make_sequences(val_videos, seq_len=SEQ_LEN, stride=STRIDE)

train_seq_df.to_csv(TRAIN_OUT, index=False)
val_seq_df.to_csv(VAL_OUT, index=False)

print("Saved:")
print(TRAIN_OUT)
print(VAL_OUT)
print("\nTrain labels:")
print(train_seq_df["label"].value_counts())
print("\nVal labels:")
print(val_seq_df["label"].value_counts())
print("\nTrain sequences:", len(train_seq_df))
print("Val sequences:", len(val_seq_df))
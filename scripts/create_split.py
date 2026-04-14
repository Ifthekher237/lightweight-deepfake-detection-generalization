import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

METADATA_ROOT = Path("data/metadata")
OUT_DIR = METADATA_ROOT

INPUT_CSV = METADATA_ROOT / "ffpp_frames.csv"
TEST_SIZE = 0.2
RANDOM_STATE = 42

df = pd.read_csv(INPUT_CSV)

train_df, val_df = train_test_split(
    df,
    test_size=TEST_SIZE,
    stratify=df["label"],
    random_state=RANDOM_STATE
)

train_df.to_csv(OUT_DIR / "train.csv", index=False)
val_df.to_csv(OUT_DIR / "val.csv", index=False)

print("Saved:")
print(OUT_DIR / "train.csv")
print(OUT_DIR / "val.csv")
print(train_df["label"].value_counts())
print(val_df["label"].value_counts())
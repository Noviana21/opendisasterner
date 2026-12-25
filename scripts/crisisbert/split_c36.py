
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from collections import Counter

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "crisisbert"

INPUT_FILE = DATA_DIR / "c36.csv"

TRAIN_FILE = DATA_DIR / "train.csv"
VAL_FILE = DATA_DIR / "validation.csv"
TEST_FILE = DATA_DIR / "test.csv"

REPORT_FILE = DATA_DIR / "split_report.txt"

RANDOM_STATE = 42

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "tweet_id",
    "text",
    "label",
    "source_dataset"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

if df["label"].isna().any():
    raise ValueError("Missing labels detected.")

if df["text"].isna().any():
    raise ValueError("Missing tweet text detected.")

print("=" * 65)
print("C36 STRATIFIED DATA SPLIT")
print("=" * 65)

print("Total records:", len(df))
print("Classes:", df["label"].nunique())

# ============================================================
# FIRST SPLIT: 90% TRAIN, 10% TEMPORARY
# ============================================================

train_df, temp_df = train_test_split(
    df,
    test_size=0.10,
    random_state=RANDOM_STATE,
    stratify=df["label"]
)

# ============================================================
# SECOND SPLIT: 5% VALIDATION, 5% TEST
# ============================================================

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=temp_df["label"]
)

# ============================================================
# SAVE DATASETS
# ============================================================

train_df.to_csv(TRAIN_FILE, index=False, encoding="utf-8-sig")
val_df.to_csv(VAL_FILE, index=False, encoding="utf-8-sig")
test_df.to_csv(TEST_FILE, index=False, encoding="utf-8-sig")

# ============================================================
# REPORT
# ============================================================

report = []

def log(message=""):
    print(message)
    report.append(str(message))


log("\n" + "=" * 65)
log("SPLIT SUMMARY")
log("=" * 65)

log(f"Train: {len(train_df)} ({len(train_df)/len(df)*100:.2f}%)")
log(f"Validation: {len(val_df)} ({len(val_df)/len(df)*100:.2f}%)")
log(f"Test: {len(test_df)} ({len(test_df)/len(df)*100:.2f}%)")

log("\nCLASS DISTRIBUTION")

for label in sorted(df["label"].unique()):
    log(f"\n{label}")
    log(f"  Train: {(train_df['label'] == label).sum()}")
    log(f"  Validation: {(val_df['label'] == label).sum()}")
    log(f"  Test: {(test_df['label'] == label).sum()}")

# ============================================================
# VALIDATION
# ============================================================

train_ids = set(train_df["tweet_id"].astype(str))
val_ids = set(val_df["tweet_id"].astype(str))
test_ids = set(test_df["tweet_id"].astype(str))

log("\n" + "=" * 65)
log("VALIDATION CHECK")
log("=" * 65)

log(f"Train-validation ID overlap: {len(train_ids & val_ids)}")
log(f"Train-test ID overlap: {len(train_ids & test_ids)}")
log(f"Validation-test ID overlap: {len(val_ids & test_ids)}")

log(f"Train classes: {train_df['label'].nunique()}")
log(f"Validation classes: {val_df['label'].nunique()}")
log(f"Test classes: {test_df['label'].nunique()}")

REPORT_FILE.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("\nFiles saved:")
print(TRAIN_FILE)
print(VAL_FILE)
print(TEST_FILE)
print(REPORT_FILE)

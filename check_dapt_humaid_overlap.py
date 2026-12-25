
import pandas as pd
from pathlib import Path

DAPT_PATH = Path("data/processed/crisislext26_mlm.txt")
HUMAID_DIR = Path("data/HUMAID-NER")

def normalize(text):
    return " ".join(str(text).casefold().split())

# Membaca corpus DAPT
with open(DAPT_PATH, "r", encoding="utf-8") as f:
    dapt_texts = {
        normalize(line)
        for line in f
        if line.strip()
    }

print("Unique DAPT texts:", len(dapt_texts))

# Memeriksa setiap split HUMAID
for split in ["train", "validation", "test"]:
    df = pd.read_parquet(HUMAID_DIR / f"{split}.parquet")

    humaid_texts = df["text"].dropna().map(normalize)

    overlap = humaid_texts.isin(dapt_texts)

    print(f"\n{split.upper()}")
    print("Total:", len(df))
    print("Overlap with DAPT:", int(overlap.sum()))
    print("Overlap percentage:", round(overlap.mean() * 100, 4), "%")

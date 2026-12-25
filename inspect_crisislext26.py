
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/CrisisLexT26")

files = sorted(DATA_DIR.glob("*/*-tweets_labeled.csv"))

all_texts = []
total_rows = 0
total_valid = 0

print("=" * 60)
print("INSPEKSI DATASET CRISISLEXT26")
print("=" * 60)
print(f"Jumlah file CSV: {len(files)}\n")

for file_path in files:
    df = pd.read_csv(file_path)

    # Nama kolom pada dataset memiliki spasi di awal.
    text_column = next(
        (column for column in df.columns if column.strip() == "Tweet Text"),
        None
    )

    if text_column is None:
        print(f"KOLOM TIDAK DITEMUKAN: {file_path}")
        continue

    texts = (
        df[text_column]
        .dropna()
        .astype(str)
        .str.strip()
    )

    valid_texts = texts[texts != ""]

    total_rows += len(df)
    total_valid += len(valid_texts)
    all_texts.extend(valid_texts.tolist())

    print(
        f"{file_path.parent.name}: "
        f"{len(df)} baris | "
        f"{len(valid_texts)} teks valid"
    )

unique_texts = set(all_texts)

print("\n" + "=" * 60)
print("RINGKASAN")
print("=" * 60)
print(f"Jumlah file             : {len(files)}")
print(f"Total baris             : {total_rows}")
print(f"Total teks valid        : {total_valid}")
print(f"Total teks unik         : {len(unique_texts)}")
print(f"Total duplikat          : {total_valid - len(unique_texts)}")
print("=" * 60)

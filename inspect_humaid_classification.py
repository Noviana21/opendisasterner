
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/HUMAID-NER")

files = {
    "train": DATA_DIR / "train.parquet",
    "validation": DATA_DIR / "validation.parquet",
    "test": DATA_DIR / "test.parquet",
}

for split, path in files.items():
    print("\n" + "=" * 60)
    print(f"DATASET: {split.upper()}")
    print("=" * 60)

    df = pd.read_parquet(path)

    print("Jumlah data:", len(df))
    print("\nKolom:")
    print(df.columns.tolist())

    print("\nTipe data:")
    print(df.dtypes)

    print("\nContoh 3 data:")
    print(df.head(3).to_string())

    if "humanitarian_category" in df.columns:
        print("\nDistribusi kategori:")
        print(df["humanitarian_category"].value_counts())

    print("\nNilai kosong:")
    print(df.isnull().sum())


from pathlib import Path
import pandas as pd
import json

# ============================================================
# PATH DATASET
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASETS = {
    "C6": PROJECT_ROOT / "data" / "CrisisLexT6",
    "C8": PROJECT_ROOT / "data" / "pheme-rumour-scheme-dataset" / "threads" / "en",
    "C26": PROJECT_ROOT / "data" / "CrisisLexT26",
}

# ============================================================
# PEMERIKSAAN CSV: C6 DAN C26
# ============================================================

def inspect_csv_dataset(name, folder):
    print("\n" + "=" * 75)
    print(f"DATASET {name}")
    print("=" * 75)

    if not folder.exists():
        print(f"FOLDER TIDAK DITEMUKAN: {folder}")
        return

    files = sorted(folder.rglob("*.csv"))
    print(f"Folder : {folder}")
    print(f"Jumlah CSV: {len(files)}")

    total_rows = 0

    for file in files:
        try:
            df = pd.read_csv(file)
            df.columns = df.columns.str.strip()

            total_rows += len(df)

            print(f"\nFile       : {file.name}")
            print(f"Jumlah baris: {len(df)}")
            print(f"Kolom      : {df.columns.tolist()}")

            if "label" in df.columns:
                print("Distribusi label:")
                print(df["label"].value_counts(dropna=False).to_string())

        except Exception as exc:
            print(f"Gagal membaca {file.name}: {exc}")

    print(f"\nTOTAL BARIS SELURUH CSV {name}: {total_rows}")


# ============================================================
# PEMERIKSAAN PHEME C8
# ============================================================

def inspect_pheme(folder):
    print("\n" + "=" * 75)
    print("DATASET C8 - PHEME")
    print("=" * 75)

    if not folder.exists():
        print(f"FOLDER TIDAK DITEMUKAN: {folder}")
        return

    print(f"Folder: {folder}")

    print(
        "{:<24} {:>10} {:>14} {:>14}".format(
            "EVENT", "THREADS", "SOURCE JSON", "REACTION JSON"
        )
    )
    print("-" * 68)

    totals = [0, 0, 0]

    for event in sorted(folder.iterdir()):
        if not event.is_dir():
            continue

        threads = [p for p in event.iterdir() if p.is_dir()]

        source_count = sum(
            len(list((thread / "source-tweets").glob("*.json")))
            for thread in threads
        )

        reaction_count = sum(
            len(list((thread / "reactions").glob("*.json")))
            for thread in threads
        )

        values = [len(threads), source_count, reaction_count]

        for i, value in enumerate(values):
            totals[i] += value

        print(
            "{:<24} {:>10} {:>14} {:>14}".format(
                event.name, *values
            )
        )

    print("-" * 68)
    print(
        "{:<24} {:>10} {:>14} {:>14}".format(
            "TOTAL", *totals
        )
    )


def audit_c26_labeled(folder):
    print("\n" + "=" * 75)
    print("AUDIT C26 - LABELED TWEETS ONLY")
    print("=" * 75)

    # Abaikan folder duplikat macOS dan file tweet-ID
    files = [
        p for p in folder.rglob("*-tweets_labeled.csv")
        if "__MACOSX" not in p.parts
    ]

    # Hilangkan duplikasi berdasarkan nama file
    unique_files = {}
    for file in files:
        unique_files.setdefault(file.name, file)

    total = 0
    print("{:<42} {:>10}".format("EVENT", "LABELED"))
    print("-" * 55)

    for filename, file in sorted(unique_files.items()):
        df = pd.read_csv(file)
        df.columns = df.columns.str.strip()

        text_col = next(
            (c for c in df.columns if c.lower() == "tweet text"),
            None
        )

        count = df[text_col].notna().sum() if text_col else 0
        event = filename.replace("-tweets_labeled.csv", "")

        print("{:<42} {:>10}".format(event, count))
        total += count

    print("-" * 55)
    print("{:<42} {:>10}".format("TOTAL C26 LABELED", total))
    print("Jumlah file unik:", len(unique_files))

# ============================================================
# JALANKAN PEMERIKSAAN
# ============================================================

if __name__ == "__main__":
    inspect_csv_dataset("C6", DATASETS["C6"])
    inspect_pheme(DATASETS["C8"])
    inspect_csv_dataset("C26", DATASETS["C26"])
    audit_c26_labeled(DATASETS["C26"])

    print("\nPEMERIKSAAN SELESAI.")

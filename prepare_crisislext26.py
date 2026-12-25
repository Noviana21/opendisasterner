
from pathlib import Path
import pandas as pd
import json

# Direktori
DATA_DIR = Path("data/CrisisLexT26")
OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Kumpulan teks dan statistik
all_texts = []
total_rows = 0
empty_texts = 0

files = sorted(DATA_DIR.glob("*/*-tweets_labeled.csv"))

print("=" * 60)
print("MENYIAPKAN KORPUS CRISISLEXT26 UNTUK MLM")
print("=" * 60)

for file_path in files:
    df = pd.read_csv(file_path)

    text_column = next(
        (c for c in df.columns if c.strip() == "Tweet Text"),
        None
    )

    if text_column is None:
        print(f"Kolom teks tidak ditemukan: {file_path}")
        continue

    total_rows += len(df)

    texts = df[text_column]

    empty_texts += texts.isna().sum()

    texts = (
        texts.dropna()
        .astype(str)
        .str.strip()
    )

    texts = texts[texts != ""]

    all_texts.extend(texts.tolist())

    print(f"{file_path.parent.name}: {len(texts)} teks")

# Deduplikasi teks identik
unique_texts = list(dict.fromkeys(all_texts))

# Simpan korpus TXT
output_file = OUTPUT_DIR / "crisislext26_mlm.txt"

with output_file.open("w", encoding="utf-8", newline="\n") as f:
    for text in unique_texts:
        f.write(text.replace("\n", " ").replace("\r", " ") + "\n")

# Simpan laporan
report = {
    "dataset": "CrisisLexT26",
    "number_of_event_files": len(files),
    "total_rows": total_rows,
    "empty_texts": int(empty_texts),
    "valid_texts_before_deduplication": len(all_texts),
    "unique_texts": len(unique_texts),
    "duplicates_removed": len(all_texts) - len(unique_texts),
    "output_file": str(output_file)
}

report_file = OUTPUT_DIR / "crisislext26_mlm_report.json"

report_file.write_text(
    json.dumps(report, indent=4, ensure_ascii=False),
    encoding="utf-8"
)

print("\n" + "=" * 60)
print("HASIL PERSIAPAN KORPUS")
print("=" * 60)

for key, value in report.items():
    print(f"{key}: {value}")

print("\nKorpus tersimpan:", output_file)
print("Laporan tersimpan:", report_file)

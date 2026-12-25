
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/CrisisLexT26")

# Periksa README utama
readme = DATA_DIR / "README.md"

print("=" * 60)
print("README UTAMA CRISISLEXT26")
print("=" * 60)

if readme.exists():
    print(readme.read_text(encoding="utf-8", errors="replace"))

# Periksa struktur dua jenis CSV
print("\n" + "=" * 60)
print("STRUKTUR FILE CSV")
print("=" * 60)

event_dirs = sorted(p for p in DATA_DIR.iterdir() if p.is_dir())

for event_dir in event_dirs[:3]:
    print(f"\nEVENT: {event_dir.name}")

    for pattern in [
        "*-tweets_labeled.csv",
        "*-tweetids_entire_period.csv"
    ]:
        files = list(event_dir.glob(pattern))

        for file_path in files:
            df = pd.read_csv(file_path)

            print(f"\nFILE: {file_path.name}")
            print("JUMLAH BARIS:", len(df))
            print("KOLOM:", df.columns.tolist())
            print("CONTOH DATA:")
            print(df.head(2).to_string(index=False))

# Periksa README salah satu event
event_readme = event_dirs[0] / "README.md"

print("\n" + "=" * 60)
print("README SALAH SATU EVENT")
print("=" * 60)

if event_readme.exists():
    print(event_readme.read_text(encoding="utf-8", errors="replace"))

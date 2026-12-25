
from pathlib import Path
import csv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
C26_DIR = PROJECT_ROOT / "data" / "CrisisLexT26"

TARGET_ID = "354439470801616898"

EVENTS = [
    "2013_Alberta_floods",
    "2013_Lac_Megantic_train_crash"
]


def read_csv(path):
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            with open(path, "r", encoding=encoding, newline="") as f:
                reader = csv.DictReader(f, skipinitialspace=True)
                rows = list(reader)

                normalized = []
                for row in rows:
                    normalized.append({
                        str(k).strip(): v
                        for k, v in row.items()
                        if k is not None
                    })

                return normalized
        except UnicodeDecodeError:
            continue

    raise ValueError(f"Cannot read: {path}")


print("=" * 70)
print("C26 CONFLICTING TWEET INSPECTION")
print("=" * 70)

for event in EVENTS:

    folder = C26_DIR / event

    files = list(folder.glob("*tweets_labeled.csv"))

    if not files:
        print(f"\nFile not found for event: {event}")
        continue

    rows = read_csv(files[0])

    matches = [
        row for row in rows
        if str(row.get("Tweet ID", "")).strip() == TARGET_ID
    ]

    print(f"\nEVENT: {event}")
    print("Matching records:", len(matches))

    for row in matches:
        for key, value in row.items():
            print(f"  {key}: {value}")

print("\n" + "=" * 70)
print("INSPECTION COMPLETED")
print("=" * 70)

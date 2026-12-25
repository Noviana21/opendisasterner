
from pathlib import Path
import csv
from collections import Counter, defaultdict

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

C26_DIR = PROJECT_ROOT / "data" / "CrisisLexT26"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "crisisbert"
OUTPUT_CSV = OUTPUT_DIR / "c26.csv"
OUTPUT_REPORT = OUTPUT_DIR / "c26_preprocessing_report.txt"


# ============================================================
# CSV READER
# ============================================================

def read_csv(path):
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            with open(
                path,
                "r",
                encoding=encoding,
                newline=""
            ) as f:

                reader = csv.DictReader(
                    f,
                    skipinitialspace=True
                )

                rows = list(reader)

                columns = [
                    str(col).strip()
                    for col in (reader.fieldnames or [])
                ]

                # Normalize column names in every row.
                normalized_rows = []

                for row in rows:
                    normalized_row = {
                        str(key).strip(): value
                        for key, value in row.items()
                        if key is not None
                    }
                    normalized_rows.append(normalized_row)

                return columns, normalized_rows

        except UnicodeDecodeError:
            continue

    raise ValueError(f"Cannot read CSV: {path}")


def find_column(columns, candidates):
    normalized = {
        str(col).strip().lower(): col
        for col in columns
        if col is not None
    }

    for candidate in candidates:
        if candidate.lower() in normalized:
            return normalized[candidate.lower()]

    return None


# ============================================================
# PREPROCESSING
# ============================================================

def main():

    if not C26_DIR.exists():
        raise FileNotFoundError(
            f"C26 directory not found: {C26_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    event_dirs = sorted(
        path for path in C26_DIR.iterdir()
        if path.is_dir()
    )

    if len(event_dirs) != 26:
        raise ValueError(
            f"Expected 26 event folders, found {len(event_dirs)}"
        )

    # tweet_id -> list of records
    candidates = defaultdict(list)

    event_stats = defaultdict(Counter)

    raw_informativeness = Counter()
    raw_information_type = Counter()
    raw_information_source = Counter()

    invalid_rows = []
    missing_files = []
    conflicting_ids = []

    total_raw_rows = 0

    print("=" * 70)
    print("CRISISLEXT26 PREPROCESSING")
    print("=" * 70)
    print("Event folders:", len(event_dirs))

    # --------------------------------------------------------
    # Process 26 event folders
    # --------------------------------------------------------

    for event_dir in event_dirs:

        event = event_dir.name

        labeled_files = [
            path for path in event_dir.rglob("*.csv")
            if path.name.lower().endswith("tweets_labeled.csv")
            and "tweetids" not in path.name.lower()
        ]

        if len(labeled_files) != 1:
            missing_files.append({
                "event": event,
                "files_found": len(labeled_files)
            })
            print(
                f"WARNING: {event}: "
                f"{len(labeled_files)} labeled files found"
            )
            continue

        path = labeled_files[0]

        columns, rows = read_csv(path)

        id_col = find_column(
            columns,
            ["Tweet ID", "tweet_id", "id"]
        )

        text_col = find_column(
            columns,
            ["Tweet Text", "tweet", "text"]
        )

        source_col = find_column(
            columns,
            ["Information Source"]
        )

        type_col = find_column(
            columns,
            ["Information Type"]
        )

        info_col = find_column(
            columns,
            ["Informativeness"]
        )

        required = {
            "Tweet ID": id_col,
            "Tweet Text": text_col,
            "Information Source": source_col,
            "Information Type": type_col,
            "Informativeness": info_col
        }

        missing_columns = [
            name for name, col in required.items()
            if col is None
        ]

        if missing_columns:
            raise ValueError(
                f"Missing columns in {path}: {missing_columns}\n"
                f"Available columns: {columns}"
            )

        total_raw_rows += len(rows)

        print(f"\nProcessing: {event}")
        print(f"  File: {path.name}")
        print(f"  Raw rows: {len(rows)}")

        for row_number, row in enumerate(rows, start=2):

            tweet_id = str(row.get(id_col) or "").strip()
            text = str(row.get(text_col) or "").strip()

            information_source = str(
                row.get(source_col) or ""
            ).strip()

            information_type = str(
                row.get(type_col) or ""
            ).strip()

            informativeness = str(
                row.get(info_col) or ""
            ).strip()

            event_stats[event]["raw_rows"] += 1

            if not tweet_id or not text:
                invalid_rows.append(
                    (event, row_number, "Missing tweet ID or text")
                )
                event_stats[event]["invalid"] += 1
                continue

            # Keep original annotation values as metadata.
            raw_information_source[information_source] += 1
            raw_information_type[information_type] += 1
            raw_informativeness[informativeness] += 1

            candidates[tweet_id].append({
                "tweet_id": tweet_id,
                "text": text,
                "label": event,
                "information_source": information_source,
                "information_type": information_type,
                "informativeness": informativeness
            })

            event_stats[event]["valid_rows"] += 1

    # --------------------------------------------------------
    # Resolve duplicate IDs
    # --------------------------------------------------------

    records = []
    duplicate_ids = 0

    for tweet_id, entries in candidates.items():

        labels = {
            entry["label"] for entry in entries
        }

        if len(labels) > 1:
            conflicting_ids.append({
                "tweet_id": tweet_id,
                "labels": sorted(labels)
            })
            continue

        duplicate_ids += len(entries) - 1

        # Keep one record for each unique tweet ID.
        records.append(entries[0])

    records.sort(
        key=lambda row: (
            row["label"],
            row["tweet_id"]
        )
    )

    # --------------------------------------------------------
    # Save CSV
    # --------------------------------------------------------

    output_columns = [
        "tweet_id",
        "text",
        "label",
        "information_source",
        "information_type",
        "informativeness"
    ]

    with open(
        OUTPUT_CSV,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=output_columns
        )

        writer.writeheader()
        writer.writerows(records)

    # --------------------------------------------------------
    # Generate report
    # --------------------------------------------------------

    label_counts = Counter(
        row["label"] for row in records
    )

    report = []

    def log(message=""):
        print(message)
        report.append(str(message))

    log("\n" + "=" * 70)
    log("C26 PREPROCESSING REPORT")
    log("=" * 70)

    log(f"Input directory: {C26_DIR}")
    log(f"Event folders: {len(event_dirs)}")
    log(f"Total raw rows: {total_raw_rows}")

    log("\nEVENT DISTRIBUTION")

    for event in sorted(event_stats):
        stats = event_stats[event]

        log(f"\n{event}")
        log(f"  Raw rows: {stats['raw_rows']}")
        log(f"  Valid rows: {stats['valid_rows']}")
        log(f"  Invalid rows: {stats['invalid']}")
        log(f"  Final unique tweets: {label_counts[event]}")

    log("\n" + "-" * 70)
    log("INFORMATIVENESS DISTRIBUTION")

    for value, count in raw_informativeness.most_common():
        log(f"  {value}: {count}")

    log("\nINFORMATION TYPE DISTRIBUTION")

    for value, count in raw_information_type.most_common():
        log(f"  {value}: {count}")

    log("\nINFORMATION SOURCE DISTRIBUTION")

    for value, count in raw_information_source.most_common():
        log(f"  {value}: {count}")

    log("\n" + "-" * 70)
    log("FINAL DATASET SUMMARY")
    log("-" * 70)

    log(f"Unique records saved: {len(records)}")
    log(f"Duplicate IDs removed: {duplicate_ids}")
    log(f"Conflicting IDs excluded: {len(conflicting_ids)}")
    log(f"Invalid rows excluded: {len(invalid_rows)}")
    log(f"Events with missing/ambiguous files: {len(missing_files)}")

    log("\nFINAL LABEL DISTRIBUTION")

    for label, count in sorted(label_counts.items()):
        log(f"  {label}: {count}")

    if conflicting_ids:
        log("\nCONFLICTING IDS")

        for item in conflicting_ids:
            log(f"  {item}")

    if invalid_rows:
        log("\nINVALID ROWS")

        for item in invalid_rows:
            log(f"  {item}")

    if missing_files:
        log("\nMISSING OR AMBIGUOUS FILES")

        for item in missing_files:
            log(f"  {item}")

    log("\n" + "=" * 70)
    log("PREPROCESSING COMPLETED")
    log("=" * 70)

    OUTPUT_REPORT.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\nCSV saved:", OUTPUT_CSV)
    print("Report saved:", OUTPUT_REPORT)


if __name__ == "__main__":
    main()

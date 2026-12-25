
from pathlib import Path
import csv
from collections import Counter, defaultdict

# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "crisisbert"

INPUT_FILES = {
    "C6": DATA_DIR / "c6.csv",
    "C8": DATA_DIR / "c8.csv",
    "C26": DATA_DIR / "c26.csv",
}

OUTPUT_CSV = DATA_DIR / "c36.csv"
OUTPUT_REPORT = DATA_DIR / "c36_build_report.txt"


# ============================================================
# HELPERS
# ============================================================

def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            with open(path, "r", encoding=encoding, newline="") as f:
                reader = csv.DictReader(f, skipinitialspace=True)
                rows = list(reader)

                normalized_rows = []
                for row in rows:
                    normalized_rows.append({
                        str(key).strip(): value
                        for key, value in row.items()
                        if key is not None
                    })

                return normalized_rows

        except UnicodeDecodeError:
            continue

    raise ValueError(f"Cannot read CSV: {path}")


def normalize_label(label):
    """
    Normalize capitalization and whitespace.
    Preserve underscores and hyphens in event names.
    """
    return " ".join(str(label or "").strip().lower().split())


# ============================================================
# BUILD C36
# ============================================================

def main():

    report = []

    def log(message=""):
        print(message)
        report.append(str(message))

    records_by_id = defaultdict(list)
    source_counts = Counter()
    source_raw_counts = Counter()

    # --------------------------------------------------------
    # Load C6, C8, C26
    # --------------------------------------------------------

    log("=" * 75)
    log("BUILD CRISISBERT C36 DATASET")
    log("=" * 75)

    for source_name, path in INPUT_FILES.items():

        rows = read_csv(path)

        log(f"\nSOURCE: {source_name}")
        log(f"File: {path.name}")
        log(f"Rows loaded: {len(rows)}")

        for row_number, row in enumerate(rows, start=2):

            tweet_id = str(row.get("tweet_id") or "").strip()
            text = str(row.get("text") or "").strip()
            original_label = str(row.get("label") or "").strip()

            if not tweet_id or not text or not original_label:
                raise ValueError(
                    f"Invalid record in {path}, row {row_number}: {row}"
                )

            label = normalize_label(original_label)

            record = {
                "tweet_id": tweet_id,
                "text": text,
                "label": label,
                "source_dataset": source_name,
                "original_label": original_label,
            }

            records_by_id[tweet_id].append(record)
            source_raw_counts[source_name] += 1

    # --------------------------------------------------------
    # Resolve duplicate IDs globally
    # --------------------------------------------------------

    final_records = []
    duplicate_same_label = 0
    conflicting_ids = []
    duplicate_text_differences = []

    for tweet_id, entries in records_by_id.items():

        labels = {entry["label"] for entry in entries}

        # A tweet with different labels is ambiguous.
        # Exclude all occurrences rather than choosing arbitrarily.
        if len(labels) > 1:
            conflicting_ids.append({
                "tweet_id": tweet_id,
                "labels": sorted(labels),
                "sources": sorted({
                    entry["source_dataset"] for entry in entries
                })
            })
            continue

        # Same ID and same label: retain one copy.
        duplicate_same_label += len(entries) - 1

        texts = {entry["text"] for entry in entries}

        if len(texts) > 1:
            duplicate_text_differences.append(tweet_id)

        # Preserve the first copy and its source.
        final_records.append(entries[0])

    # --------------------------------------------------------
    # Validate event classes
    # --------------------------------------------------------

    final_records.sort(
        key=lambda row: (row["label"], row["tweet_id"])
    )

    label_counts = Counter(
        row["label"] for row in final_records
    )

    event_labels = {
        label for label in label_counts
        if label != "off-topic"
    }

    off_topic_count = label_counts.get("off-topic", 0)

    # --------------------------------------------------------
    # Save C36
    # --------------------------------------------------------

    output_columns = [
        "tweet_id",
        "text",
        "label",
        "source_dataset"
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

        for row in final_records:
            writer.writerow({
                "tweet_id": row["tweet_id"],
                "text": row["text"],
                "label": row["label"],
                "source_dataset": row["source_dataset"]
            })

    # --------------------------------------------------------
    # Report
    # --------------------------------------------------------

    log("\n" + "=" * 75)
    log("C36 BUILD SUMMARY")
    log("=" * 75)

    for source_name in INPUT_FILES:
        log(
            f"{source_name} raw records: "
            f"{source_raw_counts[source_name]}"
        )

    log(f"Total input records: {sum(source_raw_counts.values())}")
    log(f"Unique tweet IDs before conflict removal: {len(records_by_id)}")
    log(f"Same-label duplicate copies removed: {duplicate_same_label}")
    log(f"Conflicting IDs excluded: {len(conflicting_ids)}")
    log(f"IDs with differing text copies: {len(duplicate_text_differences)}")
    log(f"Final records: {len(final_records)}")
    log(f"Unique event classes: {len(event_labels)}")
    log(f"Off-topic records: {off_topic_count}")
    log(f"Total classes including off-topic: {len(label_counts)}")

    log("\nFINAL LABEL DISTRIBUTION")

    for label, count in sorted(label_counts.items()):
        log(f"  {label}: {count}")

    log("\nEVENT CLASS VALIDATION")

    log(f"Expected event classes: 36")
    log(f"Actual event classes: {len(event_labels)}")
    log(f"Expected total classes: 37")
    log(f"Actual total classes: {len(label_counts)}")

    if len(event_labels) != 36:
        log("WARNING: Event class count does not equal 36.")

    if len(label_counts) != 37:
        log("WARNING: Total class count does not equal 37.")

    if "off-topic" not in label_counts:
        log("WARNING: off-topic class is missing.")

    if conflicting_ids:
        log("\nCONFLICTING TWEET IDS")

        for item in conflicting_ids:
            log(f"  {item}")

    if duplicate_text_differences:
        log("\nDUPLICATE IDs WITH DIFFERENT TEXT")

        for tweet_id in duplicate_text_differences:
            log(f"  {tweet_id}")

    log("\n" + "=" * 75)
    log("C36 BUILD COMPLETED")
    log("=" * 75)

    OUTPUT_REPORT.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print(f"\nC36 CSV saved: {OUTPUT_CSV}")
    print(f"Report saved: {OUTPUT_REPORT}")


if __name__ == "__main__":
    main()

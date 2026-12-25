
from pathlib import Path
import csv
from collections import Counter, defaultdict

# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
C6_DIR = PROJECT_ROOT / "data" / "CrisisLexT6"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "crisisbert"
OUTPUT_CSV = OUTPUT_DIR / "c6.csv"
OUTPUT_REPORT = OUTPUT_DIR / "c6_preprocessing_report.txt"


# ============================================================
# HELPERS
# ============================================================

def read_csv(path):
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            with open(path, "r", encoding=encoding, newline="") as f:
                sample = f.read(8192)
                f.seek(0)

                try:
                    dialect = csv.Sniffer().sniff(
                        sample, delimiters=",;\t|"
                    )
                except csv.Error:
                    dialect = csv.excel

                reader = csv.DictReader(f, dialect=dialect)
                return reader.fieldnames or [], list(reader)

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


def normalize_label(value):
    value = str(value or "").strip().lower()
    value = value.replace("_", "-").replace(" ", "-")

    if value in {
        "on-topic", "ontopic", "on-topic "
    }:
        return "on-topic"

    if value in {
        "off-topic", "offtopic"
    }:
        return "off-topic"

    return None


# ============================================================
# MAIN
# ============================================================

def main():

    if not C6_DIR.exists():
        raise FileNotFoundError(
            f"C6 directory not found: {C6_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(
        C6_DIR.rglob("*-ontopic_offtopic.csv")
    )

    if not csv_files:
        raise FileNotFoundError(
            f"No *-ontopic_offtopic.csv files found in {C6_DIR}"
        )

    # Each ID can occur in more than one event CSV.
    candidates = defaultdict(list)

    event_stats = defaultdict(Counter)
    raw_label_counts = Counter()
    invalid_rows = []
    unknown_labels = Counter()

    print("=" * 65)
    print("C6 CRISISLEXT6 PREPROCESSING")
    print("=" * 65)
    print("CSV files found:", len(csv_files))

    # --------------------------------------------------------
    # Read all event CSV files
    # --------------------------------------------------------

    for path in csv_files:

        event = path.parent.name

        columns, rows = read_csv(path)

        id_col = find_column(
            columns,
            ["tweet id", "tweet_id", "id", "id_str"]
        )

        text_col = find_column(
            columns,
            ["tweet", "tweet text", "text", "full_text"]
        )

        label_col = find_column(
            columns,
            ["label", "class", "topic"]
        )

        if not id_col or not text_col or not label_col:
            raise ValueError(
                f"\nRequired columns not found in {path}\n"
                f"Columns found: {columns}\n"
                f"Detected ID={id_col}, TEXT={text_col}, LABEL={label_col}"
            )

        print(f"\nProcessing: {event}")
        print("  File:", path.name)
        print("  Rows:", len(rows))

        for row_number, row in enumerate(rows, start=2):

            tweet_id = str(row.get(id_col) or "").strip()
            text = str(row.get(text_col) or "").strip()
            raw_label = str(row.get(label_col) or "").strip()

            raw_label_counts[raw_label] += 1
            event_stats[event]["raw_rows"] += 1

            if not tweet_id or not text:
                invalid_rows.append(
                    (str(path), row_number, "Missing ID or text")
                )
                event_stats[event]["invalid"] += 1
                continue

            normalized = normalize_label(raw_label)

            if normalized is None:
                unknown_labels[raw_label] += 1
                event_stats[event]["unknown_label"] += 1
                continue

            # CrisisLexT6:
            # on-topic -> event name
            # off-topic -> common off-topic class
            final_label = (
                event if normalized == "on-topic"
                else "off-topic"
            )

            candidates[tweet_id].append({
                "tweet_id": tweet_id,
                "text": text,
                "label": final_label,
                "event_source": event
            })

            event_stats[event][normalized] += 1

    # --------------------------------------------------------
    # Resolve duplicate IDs
    # --------------------------------------------------------

    records = []
    duplicate_ids = 0
    conflicting_ids = []

    for tweet_id, entries in candidates.items():

        labels = {entry["label"] for entry in entries}

        if len(labels) > 1:
            conflicting_ids.append({
                "tweet_id": tweet_id,
                "labels": sorted(labels),
                "events": sorted({
                    entry["event_source"] for entry in entries
                })
            })
            continue

        duplicate_ids += len(entries) - 1

        # Same ID and same label: retain one record.
        records.append({
            "tweet_id": tweet_id,
            "text": entries[0]["text"],
            "label": entries[0]["label"]
        })

    records.sort(
        key=lambda row: (row["label"], row["tweet_id"])
    )

    # --------------------------------------------------------
    # Save C6
    # --------------------------------------------------------

    with open(
        OUTPUT_CSV,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=["tweet_id", "text", "label"]
        )

        writer.writeheader()
        writer.writerows(records)

    # --------------------------------------------------------
    # Report
    # --------------------------------------------------------

    label_counts = Counter(
        row["label"] for row in records
    )

    report = []

    def log(message=""):
        print(message)
        report.append(str(message))

    log("\n" + "=" * 65)
    log("C6 PREPROCESSING REPORT")
    log("=" * 65)

    log(f"Input directory: {C6_DIR}")
    log(f"CSV files found: {len(csv_files)}")
    log(f"Total raw rows: {sum(event_stats[e]['raw_rows'] for e in event_stats)}")

    log("\nRAW LABEL VALUES")

    for label, count in raw_label_counts.most_common():
        log(f"  {label}: {count}")

    log("\nEVENT STATISTICS")

    for event in sorted(event_stats):
        stats = event_stats[event]

        log(f"\n{event}")
        log(f"  Raw rows: {stats['raw_rows']}")
        log(f"  On-topic: {stats['on-topic']}")
        log(f"  Off-topic: {stats['off-topic']}")
        log(f"  Invalid rows: {stats['invalid']}")
        log(f"  Unknown labels: {stats['unknown_label']}")

    log("\n" + "-" * 65)
    log("FINAL DATASET SUMMARY")
    log("-" * 65)

    log(f"Unique records saved: {len(records)}")
    log(f"Duplicate IDs removed: {duplicate_ids}")
    log(f"Conflicting IDs excluded: {len(conflicting_ids)}")
    log(f"Invalid rows excluded: {len(invalid_rows)}")
    log(f"Unknown label rows excluded: {sum(unknown_labels.values())}")

    log("\nFINAL LABEL DISTRIBUTION")

    for label, count in sorted(label_counts.items()):
        log(f"  {label}: {count}")

    if unknown_labels:
        log("\nUNKNOWN LABEL VALUES")

        for label, count in unknown_labels.items():
            log(f"  {label}: {count}")

    if conflicting_ids:
        log("\nCONFLICTING TWEET IDS")

        for item in conflicting_ids:
            log(
                f"  {item['tweet_id']} | "
                f"labels={item['labels']} | "
                f"events={item['events']}"
            )

    if invalid_rows:
        log("\nINVALID ROWS")

        for item in invalid_rows:
            log(f"  {item}")

    log("\n" + "=" * 65)
    log("PREPROCESSING COMPLETED")
    log("=" * 65)

    OUTPUT_REPORT.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\nCSV saved:", OUTPUT_CSV)
    print("Report saved:", OUTPUT_REPORT)


if __name__ == "__main__":
    main()

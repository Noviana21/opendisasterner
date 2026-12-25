
from pathlib import Path
import csv
import json
from collections import Counter

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
C6_DIR = PROJECT_ROOT / "data" / "CrisisLexT6"
C8_DIR = PROJECT_ROOT / "data" / "pheme-rumour-scheme-dataset"
C8_EN_DIR = C8_DIR / "threads" / "en"
C8_ANNOTATION = C8_DIR / "annotations" / "en-scheme-annotations.json"
C26_DIR = PROJECT_ROOT / "data" / "CrisisLexT26"
REPORT_DIR = PROJECT_ROOT / "reports" / "crisisbert"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_FILE = REPORT_DIR / "dataset_audit.txt"

report = []

def log(message=""):
    print(message)
    report.append(str(message))


def read_csv_file(path):
    """Read CSV with common encoding and delimiter variations."""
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
                rows = list(reader)

                return reader.fieldnames or [], rows

        except UnicodeDecodeError:
            continue

    raise ValueError(f"Cannot read encoding: {path}")


def find_column(columns, candidates):
    """Find a column using case-insensitive matching."""
    normalized = {
        str(col).strip().lower(): col
        for col in columns
        if col is not None
    }

    for candidate in candidates:
        if candidate.lower() in normalized:
            return normalized[candidate.lower()]

    return None


def audit_csv_files(folder, pattern="*.csv"):
    files = sorted(folder.rglob(pattern)) if folder.exists() else []

    log(f"\nFolder: {folder}")
    log(f"CSV files found: {len(files)}")

    total_rows = 0

    for path in files:
        try:
            columns, rows = read_csv_file(path)
            total_rows += len(rows)

            text_col = find_column(
                columns,
                ["tweet", "tweet text", "text", "full_text"]
            )

            id_col = find_column(
                columns,
                ["tweet id", "tweet_id", "id", "id_str"]
            )

            empty_text = 0
            duplicate_ids = 0
            unique_ids = set()

            if text_col:
                empty_text = sum(
                    1 for row in rows
                    if not str(row.get(text_col) or "").strip()
                )

            if id_col:
                for row in rows:
                    value = str(row.get(id_col) or "").strip()

                    if not value:
                        continue

                    if value in unique_ids:
                        duplicate_ids += 1
                    else:
                        unique_ids.add(value)

            log(f"\n  File: {path.relative_to(folder)}")
            log(f"  Rows: {len(rows)}")
            log(f"  Columns: {columns}")
            log(f"  Text column: {text_col}")
            log(f"  ID column: {id_col}")
            log(f"  Empty text: {empty_text}")
            log(f"  Duplicate IDs within file: {duplicate_ids}")

            # Show distributions of likely label columns.
            label_col = find_column(
                columns,
                [
                    "label",
                    "event",
                    "information type",
                    "information source",
                    "informativeness"
                ]
            )

            if label_col:
                distribution = Counter(
                    str(row.get(label_col) or "").strip()
                    for row in rows
                )
                log(f"  Distribution ({label_col}):")
                for label, count in distribution.most_common():
                    log(f"    {label}: {count}")

        except Exception as exc:
            log(f"\n  ERROR reading {path}: {exc}")

    log(f"\nTOTAL ROWS IN CSV FILES: {total_rows}")
    return files


# ============================================================
# C6 AUDIT
# ============================================================

def audit_c6():
    log("\n" + "=" * 70)
    log("1. C6 - CRISISLEXT6")
    log("=" * 70)

    if not C6_DIR.exists():
        log(f"ERROR: Folder not found: {C6_DIR}")
        return

    audit_csv_files(C6_DIR)


# ============================================================
# C8 / PHEME AUDIT
# ============================================================

def extract_tweet_fields(data):
    """Extract common tweet ID and text fields from PHEME JSON."""
    if not isinstance(data, dict):
        return None, None

    tweet_id = (
        data.get("id_str")
        or data.get("id")
    )

    text = (
        data.get("full_text")
        or data.get("text")
    )

    return (
        str(tweet_id) if tweet_id is not None else None,
        str(text) if text is not None else None
    )


def audit_pheme_event(event_dir):
    event = event_dir.name

    source_dir = event_dir / "source-tweets"
    reactions_dir = event_dir / "reactions"

    source_files = (
        sorted(source_dir.rglob("*.json"))
        if source_dir.exists() else []
    )

    reaction_files = (
        sorted(reactions_dir.rglob("*.json"))
        if reactions_dir.exists() else []
    )

    all_ids = set()
    source_ids = set()
    reaction_ids = set()

    source_text_count = 0
    reaction_text_count = 0
    empty_text = 0
    unreadable = 0

    def process_files(files, destination_ids, is_source):
        nonlocal source_text_count
        nonlocal reaction_text_count
        nonlocal empty_text
        nonlocal unreadable

        for path in files:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                tweet_id, text = extract_tweet_fields(data)

                if tweet_id:
                    destination_ids.add(tweet_id)
                    all_ids.add(tweet_id)

                if text and text.strip():
                    if is_source:
                        source_text_count += 1
                    else:
                        reaction_text_count += 1
                else:
                    empty_text += 1

            except Exception:
                unreadable += 1

    process_files(source_files, source_ids, True)
    process_files(reaction_files, reaction_ids, False)

    log(f"\nEvent: {event}")
    log(f"  Source tweet JSON files: {len(source_files)}")
    log(f"  Reaction JSON files: {len(reaction_files)}")
    log(f"  Source tweets with text: {source_text_count}")
    log(f"  Replies with text: {reaction_text_count}")
    log(f"  Unique source IDs: {len(source_ids)}")
    log(f"  Unique reply IDs: {len(reaction_ids)}")
    log(f"  Unique IDs combined: {len(all_ids)}")
    log(f"  Empty text records: {empty_text}")
    log(f"  Unreadable JSON files: {unreadable}")

    return {
        "event": event,
        "source_files": len(source_files),
        "reply_files": len(reaction_files),
        "source_text": source_text_count,
        "reply_text": reaction_text_count,
        "unique_ids": len(all_ids),
        "ids": all_ids
    }


def audit_pheme_annotations():
    log("\n--- PHEME ENGLISH ANNOTATIONS ---")

    if not C8_ANNOTATION.exists():
        log(f"Annotation file not found: {C8_ANNOTATION}")
        return

    counts = Counter()
    total = 0
    unreadable = 0

    with open(C8_ANNOTATION, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line or line.startswith("#"):
                continue

            try:
                row = json.loads(line)
                event = row.get("event")

                if event:
                    counts[event] += 1
                    total += 1

            except json.JSONDecodeError:
                unreadable += 1

    log(f"Total annotation records: {total}")
    log(f"Unreadable annotation lines: {unreadable}")

    for event, count in sorted(counts.items()):
        log(f"  {event}: {count}")


def audit_c8():
    log("\n" + "=" * 70)
    log("2. C8 - PHEME")
    log("=" * 70)

    if not C8_EN_DIR.exists():
        log(f"ERROR: English folder not found: {C8_EN_DIR}")
        return

    event_dirs = sorted(
        path for path in C8_EN_DIR.iterdir()
        if path.is_dir()
    )

    log(f"English event folders: {len(event_dirs)}")

    results = []

    for event_dir in event_dirs:
        results.append(audit_pheme_event(event_dir))

    log("\n--- PHEME TOTALS ---")
    log(f"Total source JSON files: {sum(x['source_files'] for x in results)}")
    log(f"Total reply JSON files: {sum(x['reply_files'] for x in results)}")
    log(f"Total source tweets with text: {sum(x['source_text'] for x in results)}")
    log(f"Total replies with text: {sum(x['reply_text'] for x in results)}")
    log(f"Total unique IDs per-event combined: {sum(x['unique_ids'] for x in results)}")

    global_ids = set()
    for result in results:
        global_ids.update(result["ids"])

    log(f"Unique IDs across all English events: {len(global_ids)}")

    audit_pheme_annotations()


# ============================================================
# C26 AUDIT
# ============================================================

def audit_c26():
    log("\n" + "=" * 70)
    log("3. C26 - CRISISLEXT26")
    log("=" * 70)

    if not C26_DIR.exists():
        log(f"ERROR: Folder not found: {C26_DIR}")
        return

    files = audit_csv_files(C26_DIR, "*tweets_labeled.csv")

    log(f"\nC26 labeled files found: {len(files)}")


# ============================================================
# MAIN
# ============================================================

def main():
    log("CRISISBERT DATASET AUDIT")
    log(f"Project directory: {PROJECT_ROOT}")
    log(f"Report output: {REPORT_FILE}")

    audit_c6()
    audit_c8()
    audit_c26()

    REPORT_FILE.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("AUDIT FINISHED")
    print(f"Report saved to: {REPORT_FILE}")
    print("=" * 70)


if __name__ == "__main__":
    main()

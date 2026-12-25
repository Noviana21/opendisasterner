
from pathlib import Path
import csv
import hashlib
from collections import Counter

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
C26_DIR = PROJECT_ROOT / "data" / "CrisisLexT26"

OUTPUT_DIR = PROJECT_ROOT / "reports" / "crisisbert"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_FILE = OUTPUT_DIR / "c26_file_inspection.txt"


# ============================================================
# HELPERS
# ============================================================

def get_file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_csv(path):
    """Read CSV and return its header and data row count."""

    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            with open(
                path,
                "r",
                encoding=encoding,
                newline=""
            ) as f:

                reader = csv.DictReader(f)

                # Normalize header whitespace for inspection.
                columns = [
                    str(col).strip()
                    for col in (reader.fieldnames or [])
                ]

                rows = list(reader)

                return columns, rows

        except UnicodeDecodeError:
            continue

    raise ValueError(f"Cannot read CSV: {path}")


# ============================================================
# MAIN
# ============================================================

def main():

    if not C26_DIR.exists():
        raise FileNotFoundError(
            f"C26 directory not found: {C26_DIR}"
        )

    report = []

    def log(message=""):
        print(message)
        report.append(str(message))

    event_dirs = sorted(
        p for p in C26_DIR.iterdir()
        if p.is_dir()
    )

    log("=" * 75)
    log("CRISISLEXT26 FILE INSPECTION")
    log("=" * 75)

    log(f"Dataset root: {C26_DIR}")
    log(f"Event folders found: {len(event_dirs)}")

    total_rows = 0
    total_files = 0
    total_duplicate_copies = 0
    events_with_multiple_files = []
    events_without_files = []
    events_with_different_files = []

    # --------------------------------------------------------
    # Inspect each event folder
    # --------------------------------------------------------

    for event_dir in event_dirs:

        event = event_dir.name

        # Search only inside this event folder.
        candidates = sorted(
            p for p in event_dir.rglob("*.csv")
            if p.name.lower().endswith("tweets_labeled.csv")
            and "tweetids" not in p.name.lower()
        )

        log("\n" + "-" * 75)
        log(f"EVENT: {event}")
        log("-" * 75)

        log(f"Event folder: {event_dir}")
        log(f"Labeled CSV candidates: {len(candidates)}")

        if not candidates:
            log("STATUS: NO LABELED FILE FOUND")
            events_without_files.append(event)
            continue

        inspected = []

        for path in candidates:

            columns, rows = inspect_csv(path)
            file_hash = get_file_hash(path)

            inspected.append({
                "path": path,
                "columns": columns,
                "rows": len(rows),
                "hash": file_hash
            })

            log(f"\nFile: {path.relative_to(C26_DIR)}")
            log(f"  Data rows: {len(rows)}")
            log(f"  Columns: {columns}")
            log(f"  SHA256: {file_hash}")

        # ----------------------------------------------------
        # Check duplicate copies
        # ----------------------------------------------------

        hashes = {
            item["hash"] for item in inspected
        }

        if len(inspected) > 1:

            events_with_multiple_files.append(event)

            if len(hashes) == 1:
                log("\nSTATUS: IDENTICAL FILE COPIES")
                log("Only one copy should be used.")
                total_duplicate_copies += len(inspected) - 1

            else:
                log("\nSTATUS: DIFFERENT FILES FOUND")
                log("Manual inspection required.")
                events_with_different_files.append(event)

        else:
            log("\nSTATUS: ONE LABELED FILE FOUND")

        # Count only one copy if files are identical.
        if len(hashes) == 1:
            total_rows += inspected[0]["rows"]
            total_files += 1

        else:
            # If different files exist, do not silently combine them.
            if len(inspected) == 1:
                total_rows += inspected[0]["rows"]
                total_files += 1

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    log("\n" + "=" * 75)
    log("FINAL INSPECTION SUMMARY")
    log("=" * 75)

    log(f"Event folders: {len(event_dirs)}")
    log(f"Usable labeled files counted: {total_files}")
    log(f"Total data rows counted: {total_rows}")
    log(f"Identical duplicate copies: {total_duplicate_copies}")

    log(
        f"Events without labeled files: "
        f"{len(events_without_files)}"
    )

    log(
        f"Events with multiple files: "
        f"{len(events_with_multiple_files)}"
    )

    log(
        f"Events with different files: "
        f"{len(events_with_different_files)}"
    )

    if events_without_files:
        log("\nEVENTS WITHOUT LABELED FILES")
        for event in events_without_files:
            log(f"  {event}")

    if events_with_multiple_files:
        log("\nEVENTS WITH MULTIPLE LABELED FILES")
        for event in events_with_multiple_files:
            log(f"  {event}")

    if events_with_different_files:
        log("\nEVENTS REQUIRING MANUAL INSPECTION")
        for event in events_with_different_files:
            log(f"  {event}")

    log("\n" + "=" * 75)
    log("INSPECTION COMPLETED")
    log("=" * 75)

    REPORT_FILE.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print(f"\nReport saved: {REPORT_FILE}")


if __name__ == "__main__":
    main()

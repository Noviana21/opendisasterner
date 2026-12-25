
from pathlib import Path
import csv
from collections import Counter

# ============================================================
# PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

C26_DIR = PROJECT_ROOT / "data" / "CrisisLexT26"

OUTPUT_DIR = PROJECT_ROOT / "reports" / "crisisbert"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_FILE = OUTPUT_DIR / "c26_detailed_audit.txt"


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

    raise ValueError(f"Cannot read: {path}")


def find_column(columns, candidates):
    normalized = {
        str(c).strip().lower(): c
        for c in columns if c is not None
    }

    for candidate in candidates:
        if candidate.lower() in normalized:
            return normalized[candidate.lower()]

    return None


def main():
    if not C26_DIR.exists():
        raise FileNotFoundError(C26_DIR)

    report = []

    def log(message=""):
        print(message)
        report.append(str(message))

    # Exclude tweet-ID files; only inspect labeled tweet files.
    files = sorted(
        p for p in C26_DIR.rglob("*.csv")
        if p.name.lower().endswith("tweets_labeled.csv")
        and "tweetids" not in p.name.lower()
    )

    log("=" * 75)
    log("CRISISLEXT26 DETAILED AUDIT")
    log("=" * 75)
    log(f"Dataset directory: {C26_DIR}")
    log(f"Labeled CSV files found: {len(files)}")

    all_ids = set()
    total_rows = 0
    total_empty_text = 0
    duplicate_ids = 0

    information_types = Counter()
    informativeness = Counter()
    information_sources = Counter()

    for index, path in enumerate(files, start=1):
        columns, rows = read_csv(path)
        total_rows += len(rows)

        id_col = find_column(
            columns, ["Tweet ID", "tweet_id", "id"]
        )
        text_col = find_column(
            columns, ["Tweet Text", "tweet", "text"]
        )
        source_col = find_column(
            columns, ["Information Source"]
        )
        type_col = find_column(
            columns, ["Information Type"]
        )
        info_col = find_column(
            columns, ["Informativeness"]
        )

        event = path.name.replace(
            "-tweets_labeled.csv", ""
        ).replace("_tweets_labeled.csv", "")

        empty_text = 0
        file_duplicates = 0

        for row in rows:
            text = str(row.get(text_col) or "").strip() if text_col else ""

            if not text:
                empty_text += 1

            if id_col:
                tweet_id = str(row.get(id_col) or "").strip()

                if tweet_id:
                    if tweet_id in all_ids:
                        file_duplicates += 1
                        duplicate_ids += 1
                    else:
                        all_ids.add(tweet_id)

            if source_col:
                information_sources[
                    str(row.get(source_col) or "").strip()
                ] += 1

            if type_col:
                information_types[
                    str(row.get(type_col) or "").strip()
                ] += 1

            if info_col:
                informativeness[
                    str(row.get(info_col) or "").strip()
                ] += 1

        total_empty_text += empty_text

        log(f"\n[{index}] EVENT: {event}")
        log(f"  File: {path.relative_to(C26_DIR)}")
        log(f"  Rows: {len(rows)}")
        log(f"  Columns: {columns}")
        log(f"  ID column: {id_col}")
        log(f"  Text column: {text_col}")
        log(f"  Information Source column: {source_col}")
        log(f"  Information Type column: {type_col}")
        log(f"  Informativeness column: {info_col}")
        log(f"  Empty text: {empty_text}")
        log(f"  Duplicate IDs encountered: {file_duplicates}")

        if rows:
            log("  Example tweet:")
            log(f"    {str(rows[0].get(text_col) or '')[:250] if text_col else 'No text column'}")

    log("\n" + "=" * 75)
    log("OVERALL SUMMARY")
    log("=" * 75)
    log(f"Labeled files: {len(files)}")
    log(f"Total rows: {total_rows}")
    log(f"Unique tweet IDs across files: {len(all_ids)}")
    log(f"Duplicate IDs encountered: {duplicate_ids}")
    log(f"Empty text rows: {total_empty_text}")

    log("\nINFORMATION TYPE DISTRIBUTION")
    for value, count in information_types.most_common():
        log(f"  {value}: {count}")

    log("\nINFORMATIVENESS DISTRIBUTION")
    for value, count in informativeness.most_common():
        log(f"  {value}: {count}")

    log("\nINFORMATION SOURCE DISTRIBUTION")
    for value, count in information_sources.most_common():
        log(f"  {value}: {count}")

    log("\n" + "=" * 75)
    log("AUDIT COMPLETED")
    log("=" * 75)

    REPORT_FILE.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print(f"\nReport saved: {REPORT_FILE}")


if __name__ == "__main__":
    main()

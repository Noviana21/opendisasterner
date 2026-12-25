
from pathlib import Path
import json
import csv
from collections import Counter, defaultdict

# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PHEME_EN_DIR = (
    PROJECT_ROOT
    / "data"
    / "pheme-rumour-scheme-dataset"
    / "threads"
    / "en"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "crisisbert"


# ============================================================
# HELPERS
# ============================================================

def load_tweet(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))

        if not isinstance(data, dict):
            return None, None

        tweet_id = data.get("id_str") or data.get("id")
        text = data.get("full_text") or data.get("text")

        if tweet_id is None or text is None:
            return None, None

        tweet_id = str(tweet_id).strip()
        text = str(text).strip()

        if not tweet_id or not text:
            return None, None

        return tweet_id, text

    except (json.JSONDecodeError, UnicodeDecodeError, OSError):
        return None, None


# ============================================================
# MAIN PREPROCESSING
# ============================================================

def main():

    if not PHEME_EN_DIR.exists():
        raise FileNotFoundError(
            f"PHEME directory not found: {PHEME_EN_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    event_dirs = sorted(
        p for p in PHEME_EN_DIR.iterdir()
        if p.is_dir()
    )

    # tweet_id -> tweet record
    unique_tweets = {}

    stats = defaultdict(Counter)
    duplicate_ids = 0
    cross_event_conflicts = []
    invalid_files = []

    print("=" * 65)
    print("C8 PHEME PREPROCESSING")
    print("=" * 65)
    print("Event folders:", len(event_dirs))

    # --------------------------------------------------------
    # Process each event
    # --------------------------------------------------------

    for event_dir in event_dirs:

        event = event_dir.name

        # IMPORTANT:
        # source-tweets and reactions are nested inside thread folders.
        all_json_files = list(event_dir.rglob("*.json"))

        source_files = [
            p for p in all_json_files
            if p.parent.name == "source-tweets"
        ]

        reaction_files = [
            p for p in all_json_files
            if p.parent.name == "reactions"
        ]

        stats[event]["source_files"] = len(source_files)
        stats[event]["reply_files"] = len(reaction_files)

        print(f"\nProcessing: {event}")
        print("  Source files:", len(source_files))
        print("  Reply files:", len(reaction_files))

        # Source tweets and replies
        for path, tweet_type in (
            [(p, "source") for p in source_files]
            + [(p, "reply") for p in reaction_files]
        ):

            tweet_id, text = load_tweet(path)

            if tweet_id is None:
                invalid_files.append(str(path))
                stats[event]["invalid"] += 1
                continue

            stats[event][f"{tweet_type}_valid"] += 1

            if tweet_id in unique_tweets:

                duplicate_ids += 1

                previous_label = unique_tweets[tweet_id]["label"]

                if previous_label != event:
                    cross_event_conflicts.append(
                        (tweet_id, previous_label, event)
                    )

                continue

            unique_tweets[tweet_id] = {
                "tweet_id": tweet_id,
                "text": text,
                "label": event
            }

    # --------------------------------------------------------
    # Save CSV
    # --------------------------------------------------------

    records = sorted(
        unique_tweets.values(),
        key=lambda x: (x["label"], x["tweet_id"])
    )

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

    report = []

    def log(message=""):
        print(message)
        report.append(str(message))

    label_counts = Counter(
        row["label"] for row in records
    )

    log("\n" + "=" * 65)
    log("C8 PREPROCESSING REPORT")
    log("=" * 65)

    log(f"Event folders: {len(event_dirs)}")

    for event in sorted(stats):

        s = stats[event]

        log(f"\nEVENT: {event}")
        log(f"  Source JSON files: {s['source_files']}")
        log(f"  Reply JSON files: {s['reply_files']}")
        log(f"  Valid source tweets: {s['source_valid']}")
        log(f"  Valid replies: {s['reply_valid']}")
        log(f"  Invalid records: {s['invalid']}")
        log(f"  Final unique tweets: {label_counts[event]}")

    log("\n" + "-" * 65)
    log("OVERALL SUMMARY")
    log("-" * 65)

    log(f"Total unique tweets: {len(records)}")
    log(f"Duplicate IDs skipped: {duplicate_ids}")
    log(f"Cross-event ID conflicts: {len(cross_event_conflicts)}")
    log(f"Invalid JSON records: {len(invalid_files)}")

    log("\nFINAL LABEL DISTRIBUTION")

    for event, count in sorted(label_counts.items()):
        log(f"  {event}: {count}")

    if cross_event_conflicts:
        log("\nCROSS-EVENT CONFLICTS")

        for item in cross_event_conflicts:
            log(f"  {item}")

    if invalid_files:
        log("\nINVALID FILES")

        for path in invalid_files:
            log(f"  {path}")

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

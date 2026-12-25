
from pathlib import Path
from collections import Counter, defaultdict
import json

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FILE = (
    PROJECT_ROOT
    / "data"
    / "pheme-rumour-scheme-dataset"
    / "annotations"
    / "en-scheme-annotations.json"
)

PAPER_COUNTS = {
    "sydneysiege": 837,
    "charliehebdo": 903,
    "ferguson": 859,
    "germanwings-crash": 248,
    "putinmissing": 59,
    "ottawashooting": 639,
    "ebola-essien": 21,
    "prince-toronto": 93,
}

counts = Counter()
support_counts = defaultdict(Counter)
tweet_ids = set()
invalid_lines = 0

with FILE.open(encoding="utf-8") as f:
    for line in f:
        line = line.strip()

        if not line or line.startswith("#"):
            continue

        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            invalid_lines += 1
            continue

        event = item.get("event")
        tweet_id = item.get("tweetid")

        if event:
            counts[event] += 1
            support_counts[event][item.get("support", "missing")] += 1

        if tweet_id:
            tweet_ids.add(tweet_id)

print("=" * 95)
print("PHEME ENGLISH ANNOTATION AUDIT")
print("=" * 95)

print(
    "{:<22} {:>10} {:>10} {:>10} {:>10} {:>10}".format(
        "EVENT", "ANNOTATED", "SUPPORT", "DENYING",
        "UNSPEC.", "PAPER"
    )
)

print("-" * 95)

for event, paper_count in PAPER_COUNTS.items():
    c = support_counts[event]

    print(
        "{:<22} {:>10} {:>10} {:>10} {:>10} {:>10}".format(
            event,
            counts[event],
            c["supporting"],
            c["denying"],
            c["underspecified"],
            paper_count,
        )
    )

print("-" * 95)
print("TOTAL ANNOTATIONS:", sum(counts.values()))
print("UNIQUE TWEET IDs:", len(tweet_ids))
print("INVALID LINES:", invalid_lines)
print("PAPER TOTAL:", sum(PAPER_COUNTS.values()))

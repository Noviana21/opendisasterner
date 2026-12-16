
import pandas as pd
import re

df = pd.read_parquet("./data/HUMAID-NER/train.parquet")

record_id = "humaid_aa4741b4ddd56995"

row = df[df["record_id"] == record_id].iloc[0]

text = row["text"]
entities = sorted(
    row["entities"],
    key=lambda x: x["start_char"]
)

matches = list(
    re.finditer(r"\w+(?:['’]\w+)*|[^\w\s]", text)
)

print("TEXT:")
print(repr(text))

print("\nENTITIES:")
for entity in entities:
    print(
        repr(entity["text"]),
        entity["entity_type"],
        entity["start_char"],
        entity["end_char"]
    )

print("\nTOKEN DAN SPAN YANG MENGENAINYA:")

for i, match in enumerate(matches):
    overlapping = [
        entity for entity in entities
        if match.start() < entity["end_char"]
        and match.end() > entity["start_char"]
    ]

    if len(overlapping) > 1:
        print("\nTOKEN:", repr(match.group()))
        print("POSISI:", match.start(), match.end())

        for entity in overlapping:
            print(
                "ENTITY:",
                repr(entity["text"]),
                entity["entity_type"],
                entity["start_char"],
                entity["end_char"]
            )

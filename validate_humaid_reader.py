
from collections import Counter

from openbioner.utils.readers import read_data_humaid

splits = ["train", "validation", "test"]

for split in splits:
    print(f"\n{'=' * 50}")
    print(f"MEMERIKSA SPLIT: {split.upper()}")
    print("=" * 50)

    data = read_data_humaid(
        "./data/HUMAID-NER",
        split
    )

    label_counts = Counter(
        token.type
        for sentence in data
        for token in sentence
    )

    total_tokens = sum(len(sentence) for sentence in data)

    print("Jumlah record :", len(data))
    print("Jumlah token  :", total_tokens)
    print("Jumlah label  :", len(label_counts))

    print("\nDistribusi label:")
    for label, count in sorted(label_counts.items()):
        print(f"{label:20s}: {count}")

    print("\nPemeriksaan BIO:")

    invalid_bio = []

    for record_index, sentence in enumerate(data):
        previous_type = None

        for token in sentence:
            tag = token.type

            if tag == "O":
                previous_type = None
                continue

            prefix, entity_type = tag.split("-", 1)

            if prefix == "B":
                previous_type = entity_type

            elif prefix == "I":
                if previous_type != entity_type:
                    invalid_bio.append(
                        (record_index, token.word, tag)
                    )

                previous_type = entity_type

    print("Jumlah BIO tidak valid:", len(invalid_bio))

    if invalid_bio:
        print("Contoh:", invalid_bio[:5])

    print("\nSelesai memeriksa", split)

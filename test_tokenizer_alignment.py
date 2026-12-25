
from openbioner.backbones.factory import load_backbone_tokenizer

BACKBONES = [
    "crisisbert",
    "crisistransformer",
    "bertweet"
]

words = ["Flood", "victims", "need", "emergency", "food"]
description = "People affected by a disaster."

for name in BACKBONES:
    print("\n" + "=" * 50)
    print("BACKBONE:", name)

    tokenizer = load_backbone_tokenizer(name)

    print("Tokenizer:", type(tokenizer).__name__)
    print("is_fast:", tokenizer.is_fast)

    try:
        encoded = tokenizer(
            words,
            text_pair=description,
            is_split_into_words=True,
            add_special_tokens=True,
            truncation=False
        )

        input_ids = encoded["input_ids"]
        tokens = tokenizer.convert_ids_to_tokens(input_ids)

        print("Tokens:", tokens)
        print("Input length:", len(input_ids))

        if not hasattr(encoded, "sequence_ids"):
            print("sequence_ids: tidak tersedia")
        else:
            print("Sequence IDs:", encoded.sequence_ids())

        if hasattr(encoded, "word_ids"):
            print("Word IDs:", encoded.word_ids())

        print("Alignment test: PASS")

    except Exception as error:
        print("Alignment test: FAIL")
        print(type(error).__name__, error)

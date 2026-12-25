
from transformers import AutoTokenizer

models = {
    "bertweet": "vinai/bertweet-base",
    "crisistransformer": "crisistransformers/CT-M1-Complete",
    "crisisbert": "models/crisisbert/trial_2",
}

sentence = "The hospital needs medical supplies."
description = "An organization providing medical services."

for name, path in models.items():
    print(f"\n========== {name.upper()} ==========")

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            path,
            normalization=True
        ) if name == "bertweet" else AutoTokenizer.from_pretrained(path)

        encoded = tokenizer(
            sentence,
            description,
            add_special_tokens=True,
            truncation=False
        )

        print("Tokenizer:", tokenizer.__class__.__name__)
        print("CLS:", tokenizer.cls_token)
        print("SEP:", tokenizer.sep_token)
        print("Input IDs:", encoded["input_ids"])
        print("PAIR:", tokenizer.convert_ids_to_tokens(encoded["input_ids"]))

    except Exception as e:
        print("ERROR:", repr(e))

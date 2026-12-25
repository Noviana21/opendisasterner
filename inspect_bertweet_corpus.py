
from pathlib import Path
from transformers import AutoTokenizer
import numpy as np

MODEL_NAME = "vinai/bertweet-base"
CORPUS_PATH = Path("data/processed/crisislext26_mlm.txt")

print("Memuat tokenizer BERTweet...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    normalization=True
)

texts = [
    line.strip()
    for line in CORPUS_PATH.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

print(f"\nJumlah teks: {len(texts)}")

lengths = []

for text in texts:
    encoded = tokenizer(
        text,
        add_special_tokens=True,
        truncation=False
    )
    lengths.append(len(encoded["input_ids"]))

lengths = np.array(lengths)

print("\n" + "=" * 50)
print("HASIL ANALISIS PANJANG TOKEN")
print("=" * 50)

print(f"Minimum       : {lengths.min()}")
print(f"Maksimum      : {lengths.max()}")
print(f"Rata-rata     : {lengths.mean():.2f}")
print(f"Median        : {np.median(lengths):.0f}")
print(f"Persentil 90  : {np.percentile(lengths, 90):.0f}")
print(f"Persentil 95  : {np.percentile(lengths, 95):.0f}")
print(f"Persentil 99  : {np.percentile(lengths, 99):.0f}")

print("\nProporsi teks:")
for limit in [64, 128, 256, 512]:
    percentage = (lengths <= limit).mean() * 100
    print(f"<= {limit:3d} token: {percentage:.2f}%")

print("\nContoh tokenisasi:")
sample = texts[0]
encoded = tokenizer(sample)

print("Teks       :", sample)
print("Token      :", tokenizer.convert_ids_to_tokens(encoded["input_ids"]))
print("Special ID :", tokenizer.all_special_tokens)

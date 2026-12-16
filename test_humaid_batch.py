import os

# Lokasi cache dan unduhan di D:
os.environ["HF_HOME"] = r"D:\SKRIPSI\hf-cache"
os.environ["HF_HUB_CACHE"] = r"D:\SKRIPSI\hf-cache\hub"
os.environ["TORCH_HOME"] = r"D:\SKRIPSI\torch-cache"

# Lokasi token Hugging Face hasil login
os.environ["HF_TOKEN_PATH"] = r"D:\HuggingFace\token"

import torch
from types import SimpleNamespace
from torch.utils.data import DataLoader

from openbioner.utils.readers import read_data_humaid
from openbioner.models.entity_descriptions import (
    get_entity_descriptions_negative
)
from openbioner.models.transformers_ner import load_bert_model
from openbioner.dataloaders.dataloader import (
    EntityRecognitionMultiClassDataset
)
from openbioner.dataloaders.batch_processor import BatchProcessor


# ==================================================
# 1. Konfigurasi pengujian
# ==================================================

OUTPUT_DIR = r"D:\SKRIPSI\opendisasterner\test_batch_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

args = SimpleNamespace(
    limit=4,
    max_sequence_length=300,
    dataset="HUMAID-NER",
    mode="tagger_multiclass",
    model="transformer",
    model_id="vinai/bertweet-base",
    model_type="BertTaggerMultiClass",
    output_dir=OUTPUT_DIR,
    checkpoint="__test_no_checkpoint__",
    only_keep_relevant_classes=False,
    mask_probability=0.7,
    mask_entity_partially=True,
    max_description_length=150,
    entity_descriptions_mode="annotation_guidelines",
    linear_dropout=0.5,
    no_cuda=False,
    device=torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
    ),
)

print("\n===== DEVICE =====")
print(args.device)


# ==================================================
# 2. Membaca data HUMAID-NER
# ==================================================

print("\n===== MEMBACA DATA =====")

sentences = read_data_humaid(
    "./data/HUMAID-NER",
    "train",
    limit=4
)

print("Jumlah sampel:", len(sentences))
print("Jumlah token:", sum(len(s) for s in sentences))


# ==================================================
# 3. Memuat entity labels dan descriptions
# ==================================================

print("\n===== ENTITY DESCRIPTIONS =====")

entity_labels, entity_descriptions = (
    get_entity_descriptions_negative(
        "annotation_guidelines",
        "HUMAID-NER",
        "train",
        False,
        "./data/HUMAID-NER",
        setting="supervised"
    )
)

print("Jumlah label:", len(entity_labels))
print("Labels:", entity_labels)
print("Jumlah descriptions:", len(entity_descriptions))

assert len(entity_labels) == 11
assert len(entity_descriptions) == 11


# ==================================================
# 4. Membuat dataset
# ==================================================

print("\n===== MEMBUAT DATASET =====")

dataset = EntityRecognitionMultiClassDataset(
    args,
    "train",
    sentences,
    entity_labels,
    entity_descriptions,
    remove_negatives=False
)

print("Jumlah features:", len(dataset))


# ==================================================
# 5. Memuat model BERTweet
# ==================================================

print("\n===== MEMUAT MODEL =====")

model = load_bert_model(
    args,
    num_classes=len(entity_labels)
)

model.eval()

print("Model:", args.model_id)
print("Jumlah kelas:", model.num_labels)
print("Use symbols:", model.use_symbols)


# ==================================================
# 6. Membuat BatchProcessor dan DataLoader
# ==================================================

print("\n===== MEMBUAT DATALOADER =====")

processor = BatchProcessor(
    args,
    model,
    dataset
)

loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=False,
    collate_fn=processor.collator,
    num_workers=0
)

batch = next(iter(loader))

inputs = processor.batch_to_dict(batch)

print("\n===== BENTUK INPUT TENSOR =====")

for key, value in inputs.items():
    if torch.is_tensor(value):
        print(key, tuple(value.shape), value.dtype)


# ==================================================
# 7. Forward pass (TANPA TRAINING)
# ==================================================

print("\n===== FORWARD PASS =====")

with torch.no_grad():
    logits, loss = model(**inputs)

print("Logits shape:", tuple(logits.shape))
print("Loss:", loss.item())

assert logits.shape[0] == 2, "Batch size tidak sesuai"
assert logits.shape[2] == 11, "Jumlah kelas tidak sesuai"
assert torch.isfinite(logits).all(), "Logits mengandung NaN/Inf"
assert torch.isfinite(loss), "Loss mengandung NaN/Inf"

print("\n====================================")
print("BATCH TEST BERHASIL!")
print("BERTweet + HUMAID-NER + MODEL COMPATIBLE")
print("Belum ada training yang dijalankan.")
print("====================================")

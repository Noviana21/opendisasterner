
import os
import argparse
import gc
import torch

from torch.utils.data import DataLoader, SequentialSampler

from openbioner.backbones.factory import load_backbone_tokenizer
from openbioner.dataloaders.dataloader import EntityRecognitionMultiClassDataset
from openbioner.dataloaders.batch_processor import BatchProcessor
from openbioner.models.entity_descriptions import get_entity_descriptions_negative
from openbioner.models.transformers_ner import load_bert_model
from openbioner.utils.readers import read_data_humaid


# ==========================================================
# 1. KONFIGURASI SMOKE TEST
# ==========================================================

BACKBONES = [
    "crisisbert",
    "crisistransformer",
    "bertweet",
]

MAX_SEQUENCE_LENGTH = 128
MAX_DESCRIPTION_LENGTH = 80

TEST_SENTENCES = 3
TEST_BATCH_SIZE = 1

OUTPUT_PATH = "./outputs/smoke_test"

# WAJIB disamakan dengan nilai --neg_weight saat training.
NEG_WEIGHT = 1.0

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ==========================================================
# 2. ARGUMENTS
# Mengikuti parameter yang dibutuhkan train.py
# ==========================================================

args = argparse.Namespace(
    seed=42,
    mode="tagger_multiclass",
    setting="zero-shot",
    dataset="humaid",

    input_path="./data/HUMAID-NER",
    entity_description_path="./data/HUMAID-NER",
    entity_descriptions_mode="annotation_guidelines",

    limit=None,
    max_samples=-1,

    max_sequence_length=MAX_SEQUENCE_LENGTH,
    max_description_length=MAX_DESCRIPTION_LENGTH,

    model="transformer",
    model_type="BertTaggerMultiClass",

    mask_entity_partially=True,
    mask_probability=0.3,
    broadscan_mask_probability=0.3,
    refine_mask_probability=0.5,

    only_keep_relevant_classes=False,

    linear_dropout=0.5,
    linear_units_symbol=100,

    neg_weight=NEG_WEIGHT,

    adam_epsilon=1e-8,
    max_grad_norm=1.0,

    batch=TEST_BATCH_SIZE,
    no_cuda=False,

    output_dir=OUTPUT_PATH,
    checkpoint="final",

    backbone=None,
    device=device,
)


# ==========================================================
# 3. LOAD DATA
# Mengikuti train.py
# ==========================================================

print("\nMemuat HUMAID-NER...")

data_train = read_data_humaid(
    args.input_path,
    "train",
)

print("Jumlah data train:", len(data_train))


# ==========================================================
# 4. LOAD ENTITY LABELS DAN DESCRIPTIONS
# Mengikuti train.py
# ==========================================================

entity_labels, entity_descriptions = get_entity_descriptions_negative(
    args.entity_descriptions_mode,
    args.dataset,
    "train",
    filter_classes="filtered_classes" in args.mode,
    entity_description_path=args.entity_description_path,
    setting=args.setting,
)

print("\nEntity labels:", entity_labels)
print("Jumlah entity labels:", len(entity_labels))

print("\nJumlah entity descriptions:", len(entity_descriptions))

if entity_labels[0] != "NEG":
    raise ValueError("Entity label pertama harus NEG.")

if len(entity_labels) != len(entity_descriptions):
    raise ValueError(
        "Jumlah labels dan descriptions tidak sama: "
        f"{len(entity_labels)} labels, "
        f"{len(entity_descriptions)} descriptions."
    )

# Dataset menggunakan deskripsi berdasarkan nama label.
# Fungsi get_entity_descriptions_negative mengembalikan list,
# sehingga pasangan label-deskripsi perlu dinormalisasi.
entity_descriptions = dict(
    zip(entity_labels, entity_descriptions)
)

if set(entity_descriptions.keys()) != set(entity_labels):
    raise ValueError("Mapping entity descriptions tidak valid.")

print("Entity descriptions mapping: PASS")


# ==========================================================
# 5. BROADSCAN GROUPS
# Mengikuti pembagian train.py
# ==========================================================

entity_types = [
    label for label in entity_labels
    if label != "NEG"
]

if len(entity_types) != 10:
    raise ValueError(
        f"Seharusnya 10 entity types, ditemukan {len(entity_types)}."
    )

broadscan_groups = [
    entity_types[i:i + 2]
    for i in range(0, len(entity_types), 2)
]

if len(broadscan_groups) != 5:
    raise ValueError("BroadScan seharusnya memiliki 5 groups.")

active_labels = broadscan_groups[0]

print("\nBroadScan Group 1:", active_labels)


# ==========================================================
# 6. PILIH DATA SMOKE TEST
# Hanya mengambil beberapa kalimat yang memiliki entity aktif.
# ==========================================================

selected_sentences = []

for sentence in data_train:

    has_active_entity = any(
        len(word.type.split("-", 1)) == 2
        and word.type.split("-", 1)[1] in active_labels
        for word in sentence
    )

    if has_active_entity:
        selected_sentences.append(sentence)

    if len(selected_sentences) >= TEST_SENTENCES:
        break

if len(selected_sentences) == 0:
    raise ValueError(
        f"Tidak ditemukan data untuk BroadScan Group 1: {active_labels}"
    )

print("Jumlah sentence smoke test:", len(selected_sentences))


# ==========================================================
# 7. SMOKE TEST KETIGA BACKBONE
# ==========================================================

results = {}

for backbone_name in BACKBONES:

    print("\n" + "=" * 70)
    print("TEST:", backbone_name.upper())
    print("=" * 70)

    args.backbone = backbone_name
    args.output_dir = os.path.join(
        OUTPUT_PATH,
        backbone_name,
    )

    os.makedirs(args.output_dir, exist_ok=True)

    net = None

    try:

        # --------------------------------------------------
        # A. TOKENIZER
        # --------------------------------------------------

        tokenizer = load_backbone_tokenizer(backbone_name)

        print("\n[A] TOKENIZER")
        print("Tokenizer:", type(tokenizer).__name__)
        print("Special tokens:", tokenizer.special_tokens_map)

        # --------------------------------------------------
        # B. CROSS-ENCODER
        # Sama dengan pemanggilan model di train.py
        # --------------------------------------------------

        print("\n[B] LOAD CROSS-ENCODER")

        net = load_bert_model(
            args,
            len(entity_labels),
        )

        net.to(device)
        net.train()
        net.zero_grad(set_to_none=True)

        print("Cross-Encoder: PASS")
        print("Backbone:", backbone_name)
        print("Number of labels:", len(entity_labels))

        # --------------------------------------------------
        # C. DATASET BROADSCAN
        # --------------------------------------------------

        print("\n[C] BUILD DATASET")

        args.mask_probability = args.broadscan_mask_probability

        dataset = EntityRecognitionMultiClassDataset(
            args=args,
            split="train",
            sentences=selected_sentences,
            entity_labels=entity_labels,
            entity_descriptions=entity_descriptions,
            remove_negatives=True,
            active_entity_labels=active_labels,
        )

        if len(dataset) == 0:
            raise ValueError("Dataset kosong.")

        print("Dataset features:", len(dataset))

        # --------------------------------------------------
        # D. VALIDASI FEATURES
        # NEG + 2 positive candidates = 3 candidates
        # --------------------------------------------------

        print("\n[D] VALIDATE FEATURES")

        expected_candidates = 1 + len(active_labels)

        for feature_idx in range(len(dataset)):

            feature = dataset[feature_idx]

            if len(feature.input_ids_list) != expected_candidates:
                raise ValueError(
                    f"Feature {feature_idx}: jumlah kandidat tidak sesuai. "
                    f"Expected={expected_candidates}, "
                    f"Actual={len(feature.input_ids_list)}"
                )

            if len(feature.label_id) != feature.sep_index:
                raise ValueError(
                    f"Feature {feature_idx}: label-token alignment gagal."
                )

            for input_ids, attention_mask, segment_ids in zip(
                feature.input_ids_list,
                feature.input_mask_list,
                feature.segment_ids_list,
            ):

                if not (
                    len(input_ids)
                    == len(attention_mask)
                    == len(segment_ids)
                ):
                    raise ValueError(
                        f"Feature {feature_idx}: panjang input tidak konsisten."
                    )

                if len(input_ids) > MAX_SEQUENCE_LENGTH:
                    raise ValueError(
                        f"Feature {feature_idx}: input melebihi batas panjang."
                    )

        print("Feature validation: PASS")
        print("Candidates per sentence:", expected_candidates)

        # --------------------------------------------------
        # E. BATCH PROCESSOR DAN DATALOADER
        # Mengikuti train.py
        # --------------------------------------------------

        print("\n[E] BUILD DATALOADER")

        sampler = SequentialSampler(dataset)

        processor = BatchProcessor(
            args=args,
            model=net,
            dataset=dataset,
        )

        dataloader = DataLoader(
            dataset,
            sampler=sampler,
            batch_size=args.batch,
            collate_fn=processor.collator,
        )

        print("BatchProcessor: PASS")

        # --------------------------------------------------
        # F. FORWARD
        # --------------------------------------------------

        print("\n[F] FORWARD")

        batch = next(iter(dataloader))

        batch = tuple(
            tensor.to(device)
            for tensor in batch
        )

        inputs = processor.batch_to_dict(batch)

        print(
            "Input shape:",
            tuple(inputs["input_ids"].shape),
        )

        if inputs["input_ids"].shape[0] != expected_candidates:
            raise ValueError(
                "Jumlah kandidat pada batch tidak sesuai: "
                f"{inputs['input_ids'].shape[0]}"
            )

        predictions, loss = net(**inputs)

        print("Prediction shape:", tuple(predictions.shape))
        print("Loss:", loss.detach().item())

        if predictions.shape[-1] != expected_candidates:
            raise ValueError(
                "Dimensi output tidak sesuai jumlah kandidat."
            )

        if not torch.isfinite(predictions).all():
            raise ValueError("Predictions mengandung NaN atau Inf.")

        if not torch.isfinite(loss):
            raise ValueError("Loss mengandung NaN atau Inf.")

        # --------------------------------------------------
        # G. VALIDASI TARGET DAN LOSS
        # --------------------------------------------------

        print("\n[G] VALIDATE LOSS")

        labels = inputs["labels"]
        valid_labels = labels[labels != -100]

        if valid_labels.numel() == 0:
            raise ValueError("Tidak ada target label valid.")

        if valid_labels.min().item() < 0:
            raise ValueError("Target label negatif tidak valid.")

        if valid_labels.max().item() >= expected_candidates:
            raise ValueError("Target label melebihi jumlah kandidat.")

        print("Target labels: PASS")
        print("Loss validation: PASS")

        # --------------------------------------------------
        # H. BACKWARD
        # --------------------------------------------------

        print("\n[H] BACKWARD")

        loss.backward()

        gradient_count = sum(
            1
            for parameter in net.parameters()
            if parameter.requires_grad
            and parameter.grad is not None
            and torch.isfinite(parameter.grad).all().item()
        )

        if gradient_count == 0:
            raise ValueError("Tidak ditemukan gradient yang valid.")

        print("Parameters with valid gradients:", gradient_count)
        print("Backward: PASS")

        results[backbone_name] = "PASS"

        print(
            f"\n{backbone_name.upper()}: "
            "BACKBONE + TOKENIZER + DATASET + "
            "BATCH PROCESSOR + FORWARD + BACKWARD PASS"
        )

    except Exception as error:

        results[backbone_name] = f"FAILED: {error}"

        print("\nSMOKE TEST FAILED")
        print(type(error).__name__ + ":", error)

    finally:

        if net is not None:
            del net

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ==========================================================
# 8. HASIL AKHIR
# ==========================================================

print("\n" + "=" * 70)
print("SMOKE TEST SUMMARY")
print("=" * 70)

for backbone_name, status in results.items():
    print(f"{backbone_name.upper():20s}: {status}")

if all(status == "PASS" for status in results.values()):
    print("\nALL BACKBONES PASSED.")
else:
    print("\nSOME BACKBONES FAILED. Periksa error di atas.")

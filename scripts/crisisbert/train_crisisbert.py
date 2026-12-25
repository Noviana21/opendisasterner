
import os
import json
import random
import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from tqdm import tqdm

from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "distilbert-base-uncased"

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "crisisbert"
MODEL_DIR = PROJECT_ROOT / "models" / "crisisbert"
REPORT_DIR = PROJECT_ROOT / "reports" / "crisisbert"

TRAIN_FILE = DATA_DIR / "train.csv"
VAL_FILE = DATA_DIR / "validation.csv"
TEST_FILE = DATA_DIR / "test.csv"

# MODEL_DIR.mkdir(parents=True, exist_ok=True)
# REPORT_DIR.mkdir(parents=True, exist_ok=True)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

LEARNING_RATE = 5e-5
EPOCHS = 3
TRIALS = 2

EFFECTIVE_BATCH_SIZE = 32
MICRO_BATCH_SIZE = 4
GRADIENT_ACCUMULATION = EFFECTIVE_BATCH_SIZE // MICRO_BATCH_SIZE

MAX_LENGTH = 128
WORD_DROPOUT = 0.25

SEEDS = [42, 123]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# DATASET
# ============================================================

class CrisisDataset(Dataset):

    def __init__(self, dataframe, tokenizer, label2id):
        self.texts = dataframe["text"].fillna("").astype(str).tolist()
        self.labels = [
            label2id[label] for label in dataframe["label"]
        ]

        self.encodings = tokenizer(
            self.texts,
            truncation=True,
            max_length=MAX_LENGTH,
            padding=False
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {
            key: torch.tensor(value[index], dtype=torch.long)
            for key, value in self.encodings.items()
        }

        item["labels"] = torch.tensor(
            self.labels[index],
            dtype=torch.long
        )

        return item


def make_collate_fn(tokenizer):
    def collate_fn(batch):
        labels = torch.stack([item["labels"] for item in batch])

        features = [
            {key: value for key, value in item.items()
             if key != "labels"}
            for item in batch
        ]

        padded = tokenizer.pad(
            features,
            padding=True,
            return_tensors="pt"
        )

        padded["labels"] = labels
        return padded

    return collate_fn


# ============================================================
# WORD DROPOUT
# ============================================================

def apply_word_dropout(input_ids, attention_mask, tokenizer):

    dropped = input_ids.clone()

    special_ids = set(tokenizer.all_special_ids)
    eligible = attention_mask.bool() & input_ids.ne(tokenizer.pad_token_id)

    for special_id in special_ids:
        eligible = eligible & input_ids.ne(special_id)

    random_mask = torch.rand(
        input_ids.shape,
        device=input_ids.device
    ) < WORD_DROPOUT

    dropout_mask = eligible & random_mask

    dropped[dropout_mask] = tokenizer.unk_token_id

    return dropped


# ============================================================
# EVALUATION
# ============================================================

def evaluate(model, loader, use_amp=True):

    model.eval()

    all_predictions = []
    all_labels = []
    total_loss = 0.0

    with torch.no_grad():

        for batch in tqdm(loader, desc="Evaluating", leave=False):

            batch = {
                key: value.to(DEVICE)
                for key, value in batch.items()
            }

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(DEVICE.type == "cuda" and use_amp)
            ):
                outputs = model(**batch)

            total_loss += outputs.loss.item()

            predictions = torch.argmax(
                outputs.logits,
                dim=1
            )

            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(batch["labels"].cpu().numpy())

    return {
        "loss": total_loss / max(len(loader), 1),
        "accuracy": accuracy_score(all_labels, all_predictions),
        "macro_f1": f1_score(
            all_labels,
            all_predictions,
            average="macro",
            zero_division=0
        ),
        "predictions": all_predictions,
        "labels": all_labels
    }


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 60)
print("CRISISBERT TRAINING")
print("=" * 60)

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM:", round(
        torch.cuda.get_device_properties(0).total_memory / 1024**3,
        2
    ), "GB")

train_df = pd.read_csv(TRAIN_FILE)
val_df = pd.read_csv(VAL_FILE)
test_df = pd.read_csv(TEST_FILE)

assert train_df["text"].notna().all()
assert train_df["label"].notna().all()

labels = sorted(train_df["label"].unique().tolist())
label2id = {label: index for index, label in enumerate(labels)}
id2label = {index: label for label, index in label2id.items()}

assert set(val_df["label"]).issubset(set(labels))
assert set(test_df["label"]).issubset(set(labels))

print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))
print("Number of classes:", len(labels))

with open(
    os.path.join(REPORT_DIR, "label_mapping.json"),
    "w",
    encoding="utf-8"
) as file:
    json.dump(label2id, file, indent=4)


# ============================================================
# TOKENIZER AND DATALOADERS
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

train_dataset = CrisisDataset(train_df, tokenizer, label2id)
val_dataset = CrisisDataset(val_df, tokenizer, label2id)
test_dataset = CrisisDataset(test_df, tokenizer, label2id)

collate_fn = make_collate_fn(tokenizer)

train_loader = DataLoader(
    train_dataset,
    batch_size=MICRO_BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

val_loader = DataLoader(
    val_dataset,
    batch_size=MICRO_BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

test_loader = DataLoader(
    test_dataset,
    batch_size=MICRO_BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_trial(trial_number, seed):

    print("\n" + "=" * 60)
    print(f"TRIAL {trial_number}/{TRIALS} | SEED {seed}")
    print("=" * 60)

    set_seed(seed)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(labels),
        label2id=label2id,
        id2label=id2label
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(DEVICE.type == "cuda")
    )

    best_macro_f1 = -1.0
    history = []

    for epoch in range(EPOCHS):

        model.train()
        optimizer.zero_grad(set_to_none=True)

        total_loss = 0.0

        progress = tqdm(
            enumerate(train_loader),
            total=len(train_loader),
            desc=f"Trial {trial_number} Epoch {epoch + 1}/{EPOCHS}"
        )

        for step, batch in progress:

            batch = {
                key: value.to(DEVICE)
                for key, value in batch.items()
            }

            labels_batch = batch.pop("labels")

            # Word dropout hanya diterapkan saat training.
            batch["input_ids"] = apply_word_dropout(
                batch["input_ids"],
                batch["attention_mask"],
                tokenizer
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(DEVICE.type == "cuda")
            ):
                outputs = model(
                    **batch,
                    labels=labels_batch
                )

                current_accumulation = min(
                    GRADIENT_ACCUMULATION,
                    len(train_loader) - (step // GRADIENT_ACCUMULATION) * GRADIENT_ACCUMULATION
                )

                loss = outputs.loss / current_accumulation

            scaler.scale(loss).backward()

            # total_loss += loss.item() * GRADIENT_ACCUMULATION
            total_loss += loss.item() * current_accumulation

            should_update = (
                (step + 1) % GRADIENT_ACCUMULATION == 0
                or (step + 1) == len(train_loader)
            )

            if should_update:

                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0
                )

                scaler.step(optimizer)
                scaler.update()

                optimizer.zero_grad(set_to_none=True)

            # progress.set_postfix(
            #     loss=f"{loss.item() * GRADIENT_ACCUMULATION:.4f}"
            # )
            progress.set_postfix(
                loss=f"{loss.item() * current_accumulation:.4f}"
            )

        train_loss = total_loss / len(train_loader)

        val_result = evaluate(model, val_loader)

        epoch_result = {
            "trial": trial_number,
            "seed": seed,
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "validation_loss": val_result["loss"],
            "validation_accuracy": val_result["accuracy"],
            "validation_macro_f1": val_result["macro_f1"]
        }

        history.append(epoch_result)

        print(
            f"\nEpoch {epoch + 1}: "
            f"Train Loss={train_loss:.4f} | "
            f"Val Accuracy={val_result['accuracy']:.4f} | "
            f"Val Macro F1={val_result['macro_f1']:.4f}"
        )

        if val_result["macro_f1"] > best_macro_f1:

            best_macro_f1 = val_result["macro_f1"]

            trial_dir = MODEL_DIR / f"trial_{trial_number}"
            trial_dir.mkdir(parents=True, exist_ok=True)

            model.save_pretrained(trial_dir)
            tokenizer.save_pretrained(trial_dir)

            with open(
                os.path.join(trial_dir, "best_validation.json"),
                "w",
                encoding="utf-8"
            ) as file:
                json.dump(epoch_result, file, indent=4)

    del model
    del optimizer
    del scaler

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    return history, best_macro_f1


# ============================================================
# RUN TWO TRIALS
# ============================================================

all_history = []
trial_results = []

for trial_number, seed in enumerate(SEEDS, start=1):

    history, best_f1 = train_trial(trial_number, seed)

    all_history.extend(history)

    trial_results.append({
        "trial": trial_number,
        "seed": seed,
        "best_validation_macro_f1": best_f1
    })

pd.DataFrame(all_history).to_csv(
    os.path.join(REPORT_DIR, "training_history.csv"),
    index=False
)

pd.DataFrame(trial_results).to_csv(
    os.path.join(REPORT_DIR, "trial_results.csv"),
    index=False
)


# ============================================================
# SELECT BEST TRIAL AND TEST ONCE
# ============================================================

best_trial = max(
    trial_results,
    key=lambda item: item["best_validation_macro_f1"]
)

best_trial_dir = os.path.join(
    MODEL_DIR,
    f"trial_{best_trial['trial']}"
)

print("\nBest trial:", best_trial)

best_model = AutoModelForSequenceClassification.from_pretrained(
    best_trial_dir
).to(DEVICE)

test_result = evaluate(best_model, test_loader)

report = classification_report(
    test_result["labels"],
    test_result["predictions"],
    labels=list(range(len(labels))),
    target_names=labels,
    output_dict=True,
    zero_division=0
)

print("\nTEST RESULTS")
print("Accuracy:", test_result["accuracy"])
print("Macro F1:", test_result["macro_f1"])

with open(
    os.path.join(REPORT_DIR, "test_classification_report.json"),
    "w",
    encoding="utf-8"
) as file:
    json.dump(report, file, indent=4)

cm = confusion_matrix(
    test_result["labels"],
    test_result["predictions"],
    labels=list(range(len(labels)))
)

pd.DataFrame(
    cm,
    index=labels,
    columns=labels
).to_csv(
    os.path.join(REPORT_DIR, "confusion_matrix.csv")
)

with open(
    os.path.join(REPORT_DIR, "final_test_results.json"),
    "w",
    encoding="utf-8"
) as file:
    json.dump({
        "best_trial": best_trial["trial"],
        "best_seed": best_trial["seed"],
        "test_accuracy": test_result["accuracy"],
        "test_macro_f1": test_result["macro_f1"]
    }, file, indent=4)

print("\nTRAINING COMPLETED.")

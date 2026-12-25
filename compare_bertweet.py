
import os
import json
import random
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.nn import CrossEntropyLoss
from torch.nn.utils import clip_grad_norm_
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    f1_score
)
from tqdm import tqdm


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42

DATA_DIR = Path("data/HUMAID-NER")
OUTPUT_DIR = Path("outputs/bertweet_comparison")

BASE_MODEL = "vinai/bertweet-base"
DAPT_MODEL = "models/bertweet_dapt_v2/best"

MAX_LENGTH = 128
BATCH_SIZE = 1
GRADIENT_ACCUMULATION = 16

EPOCHS = 5
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01

PATIENCE = 2

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 3. LOAD DATASET
# ============================================================

train_df = pd.read_parquet(DATA_DIR / "train.parquet")
val_df = pd.read_parquet(DATA_DIR / "validation.parquet")
test_df = pd.read_parquet(DATA_DIR / "test.parquet")

labels = sorted(train_df["humanitarian_category"].unique())

label2id = {
    label: idx
    for idx, label in enumerate(labels)
}

id2label = {
    idx: label
    for label, idx in label2id.items()
}

NUM_LABELS = len(labels)

print("\n========== DATASET ==========")
print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))
print("Classes:", NUM_LABELS)

for split_name, df in [
    ("Train", train_df),
    ("Validation", val_df),
    ("Test", test_df)
]:
    unknown = set(df["humanitarian_category"]) - set(labels)

    if unknown:
        raise ValueError(
            f"Unknown labels in {split_name}: {unknown}"
        )

print("\nLabels:", labels)


# ============================================================
# 4. TOKENIZER
# ============================================================

# Gunakan tokenizer BERTweet yang sama untuk kedua model.
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)


# ============================================================
# 5. DATASET CLASS
# ============================================================

class HumaidClassificationDataset(Dataset):

    def __init__(self, dataframe, tokenizer):
        self.texts = dataframe["text"].astype(str).tolist()

        self.labels = [
            label2id[label]
            for label in dataframe["humanitarian_category"]
        ]

        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):

        encoding = self.tokenizer(
            self.texts[index],
            truncation=True,
            max_length=MAX_LENGTH,
            padding="max_length",
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(
                self.labels[index],
                dtype=torch.long
            )
        }


train_dataset = HumaidClassificationDataset(
    train_df, tokenizer
)

val_dataset = HumaidClassificationDataset(
    val_df, tokenizer
)

test_dataset = HumaidClassificationDataset(
    test_df, tokenizer
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ============================================================
# 6. CLASS WEIGHTS
# ============================================================

class_counts = train_df["humanitarian_category"].value_counts()

class_weights = torch.tensor(
    [
        len(train_df) / (NUM_LABELS * class_counts[label])
        for label in labels
    ],
    dtype=torch.float
).to(DEVICE)


# ============================================================
# 7. EVALUATION
# ============================================================

def evaluate(model, dataloader, criterion):

    model.eval()

    total_loss = 0.0
    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for batch in tqdm(
            dataloader,
            desc="Evaluating",
            leave=False
        ):

            batch = {
                key: value.to(DEVICE)
                for key, value in batch.items()
            }

            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"]
            )

            loss = criterion(
                outputs.logits,
                batch["labels"]
            )

            total_loss += loss.item()

            predictions = torch.argmax(
                outputs.logits,
                dim=1
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                batch["labels"].cpu().numpy()
            )

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision, recall, macro_f1, _ = (
        precision_recall_fscore_support(
            all_labels,
            all_predictions,
            average="macro",
            zero_division=0
        )
    )

    _, _, weighted_f1, _ = (
        precision_recall_fscore_support(
            all_labels,
            all_predictions,
            average="weighted",
            zero_division=0
        )
    )

    return {
        "loss": total_loss / len(dataloader),
        "accuracy": accuracy,
        "precision_macro": precision,
        "recall_macro": recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "predictions": all_predictions,
        "labels": all_labels
    }


# ============================================================
# 8. TRAINING FUNCTION
# ============================================================

def run_experiment(model_name, model_path):

    print("\n" + "=" * 65)
    print("STARTING:", model_name)
    print("=" * 65)

    set_seed(SEED)

    output_path = OUTPUT_DIR / model_name
    output_path.mkdir(parents=True, exist_ok=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=NUM_LABELS,
        id2label=id2label,
        label2id=label2id
    )

    model.to(DEVICE)

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    updates_per_epoch = (
        len(train_loader) + GRADIENT_ACCUMULATION - 1
    ) // GRADIENT_ACCUMULATION

    total_steps = updates_per_epoch * EPOCHS

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.06),
        num_training_steps=total_steps
    )

    criterion = CrossEntropyLoss(
        weight=class_weights
    )

    history = []
    best_f1 = -1.0
    epochs_without_improvement = 0

    for epoch in range(EPOCHS):

        print(f"\n--- Epoch {epoch + 1}/{EPOCHS} ---")

        model.train()

        total_train_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        progress = tqdm(
            enumerate(train_loader),
            total=len(train_loader),
            desc=f"Training {model_name}"
        )

        for step, batch in progress:

            batch = {
                key: value.to(DEVICE)
                for key, value in batch.items()
            }

            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"]
            )

            loss = criterion(
                outputs.logits,
                batch["labels"]
            )

            total_train_loss += loss.item()

            loss = loss / GRADIENT_ACCUMULATION
            loss.backward()

            is_update_step = (
                (step + 1) % GRADIENT_ACCUMULATION == 0
                or (step + 1) == len(train_loader)
            )

            if is_update_step:

                clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0
                )

                optimizer.step()
                scheduler.step()

                optimizer.zero_grad(set_to_none=True)

            progress.set_postfix(
                loss=f"{loss.item() * GRADIENT_ACCUMULATION:.4f}"
            )

        train_loss = total_train_loss / len(train_loader)

        val_metrics = evaluate(
            model,
            val_loader,
            criterion
        )

        print("\nTrain Loss:", round(train_loss, 4))
        print("Validation Loss:", round(val_metrics["loss"], 4))
        print("Validation Accuracy:", round(val_metrics["accuracy"], 4))
        print("Validation Macro F1:", round(val_metrics["macro_f1"], 4))

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "validation_loss": val_metrics["loss"],
            "validation_accuracy": val_metrics["accuracy"],
            "validation_macro_f1": val_metrics["macro_f1"]
        })

        # Select best checkpoint using validation Macro F1
        if val_metrics["macro_f1"] > best_f1:

            best_f1 = val_metrics["macro_f1"]
            epochs_without_improvement = 0

            model.save_pretrained(
                output_path / "best"
            )

            tokenizer.save_pretrained(
                output_path / "best"
            )

            print("Best checkpoint saved.")

        else:

            epochs_without_improvement += 1

            print(
                "No improvement:",
                f"{epochs_without_improvement}/{PATIENCE}"
            )

        if epochs_without_improvement >= PATIENCE:

            print("Early stopping activated.")
            break

    # Save training history
    with open(
        output_path / "training_history.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            history,
            f,
            indent=4
        )

    # ========================================================
    # 9. FINAL TEST USING BEST CHECKPOINT
    # ========================================================

    print("\nLoading best checkpoint for test evaluation...")

    best_model = AutoModelForSequenceClassification.from_pretrained(
        output_path / "best"
    ).to(DEVICE)

    test_metrics = evaluate(
        best_model,
        test_loader,
        criterion
    )

    print("\n========== TEST RESULTS ==========")
    print("Test Loss:", round(test_metrics["loss"], 4))
    print("Test Accuracy:", round(test_metrics["accuracy"], 4))
    print("Test Macro F1:", round(test_metrics["macro_f1"], 4))
    print("Test Weighted F1:", round(test_metrics["weighted_f1"], 4))

    report = classification_report(
        test_metrics["labels"],
        test_metrics["predictions"],
        labels=list(range(NUM_LABELS)),
        target_names=labels,
        output_dict=True,
        zero_division=0
    )

    with open(
        output_path / "test_report.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(report, f, indent=4)

    results = {
        "model": model_name,
        "best_validation_macro_f1": best_f1,
        "test_loss": test_metrics["loss"],
        "test_accuracy": test_metrics["accuracy"],
        "test_precision_macro": test_metrics["precision_macro"],
        "test_recall_macro": test_metrics["recall_macro"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_weighted_f1": test_metrics["weighted_f1"]
    }

    del model
    del best_model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results


# ============================================================
# 10. RUN BOTH EXPERIMENTS
# ============================================================

if __name__ == "__main__":

    print("Device:", DEVICE)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    results.append(
        run_experiment(
            "bertweet_original",
            BASE_MODEL
        )
    )

    results.append(
        run_experiment(
            "bertweet_dapt",
            DAPT_MODEL
        )
    )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR / "comparison_results.csv",
        index=False
    )

    print("\n========== FINAL COMPARISON ==========")
    print(results_df.to_string(index=False))

    print("\nResults saved to:", OUTPUT_DIR)

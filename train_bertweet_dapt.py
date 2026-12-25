
import os
import json
import math
import random
import gc
import shutil
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForMaskedLM,
    # DataCollatorForLanguageModeling,
    get_linear_schedule_with_warmup,
)
from tqdm.auto import tqdm


# ============================================================
# 1. KONFIGURASI
# ============================================================

# tambahan
# Adaptasi parameter pretraining dari paper referensi DAPT.
# ----------------------------------------

# MODEL_NAME = "vinai/bertweet-base"
# tambahan: model awal lokal di KOMPUTER INI
MODEL_NAME = "models/bertweet_base"
CORPUS_PATH = "data/processed/crisislext26_mlm.txt"

OUTPUT_DIR = "models/bertweet_dapt_v3"
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
BEST_MODEL_DIR = os.path.join(OUTPUT_DIR, "best")

SEED = 123

MAX_LENGTH = 128
MLM_PROBABILITY = 0.20

BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 24

EPOCHS = 10
USE_EARLY_STOPPING = False
EARLY_STOPPING_PATIENCE = 2
MIN_DELTA = 0.0

LEARNING_RATE = 5e-5
ADAM_BETAS = (0.9, 0.99)
ADAM_EPSILON = 1e-8
WEIGHT_DECAY = 0.0
WARMUP_RATIO = 0.0

VALIDATION_RATIO = 0.05
NUM_WORKERS = 0

# ----------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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
# 3. DATASET
# ============================================================

class SafeMLMCollator:
    def __init__(self, tokenizer, mlm_probability=0.15):
        self.tokenizer = tokenizer
        self.mlm_probability = mlm_probability

    def __call__(self, features):

        batch = self.tokenizer.pad(
            features,
            padding="max_length",
            return_tensors="pt",
        )

        input_ids = batch["input_ids"].clone()
        labels = input_ids.clone()
        special_tokens_mask = torch.tensor(
            [
                self.tokenizer.get_special_tokens_mask(
                    row.tolist(),
                    already_has_special_tokens=True,
                )
                for row in input_ids
            ],
            dtype=torch.bool,
        )
        # Jangan mask padding atau special tokens.
        eligible = (
            (batch["attention_mask"] == 1)
            & (~special_tokens_mask)
        )
        probability_matrix = torch.full(
            labels.shape,
            self.mlm_probability,
        )
        probability_matrix.masked_fill_(~eligible, 0.0)
        masked_indices = (
            torch.bernoulli(probability_matrix).bool()
        )
        # Pastikan setiap tweet memiliki minimal satu target MLM.
        for i in range(input_ids.size(0)):
            candidates = torch.where(eligible[i])[0]

            if len(candidates) == 0:
                raise ValueError(
                    "Tweet tidak memiliki token yang dapat dimasking."
                )

            if not masked_indices[i].any():
                chosen = candidates[
                    torch.randint(len(candidates), (1,))
                ]
                masked_indices[i, chosen] = True
        labels[~masked_indices] = -100
        # 80% diganti mask token.
        indices_replaced = (
            torch.bernoulli(
                torch.full(labels.shape, 0.8)
            ).bool()
            & masked_indices
        )
        input_ids[indices_replaced] = (
            self.tokenizer.mask_token_id
        )
        # 10% diganti token acak.
        indices_random = (
            torch.bernoulli(
                torch.full(labels.shape, 0.5)
            ).bool()
            & masked_indices
            & (~indices_replaced)
        )
        random_words = torch.randint(
            len(self.tokenizer),
            labels.shape,
            dtype=torch.long,
        )
        input_ids[indices_random] = random_words[indices_random]
        batch["input_ids"] = input_ids
        batch["labels"] = labels

        return batch

class TweetDataset(Dataset):

    def __init__(self, texts, tokenizer):
        self.texts = texts
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        return self.tokenizer(
            self.texts[index],
            truncation=True,
            max_length=MAX_LENGTH,
            padding="max_length",
        )

def load_corpus(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Corpus tidak ditemukan: {path}"
        )

    with open(path, "r", encoding="utf-8") as file:
        texts = [
            line.strip()
            for line in file
            if line.strip()
        ]

    if len(texts) < 2:
        raise ValueError("Corpus terlalu sedikit.")

    return texts


def split_dataset(texts):
    indices = list(range(len(texts)))

    random.shuffle(indices)

    validation_size = max(
        1,
        int(len(texts) * VALIDATION_RATIO)
    )

    validation_indices = indices[:validation_size]
    train_indices = indices[validation_size:]

    train_texts = [texts[i] for i in train_indices]
    validation_texts = [texts[i] for i in validation_indices]

    return train_texts, validation_texts


# ============================================================
# 4. CHECKPOINT
# ============================================================

# tambahan
def save_tokenizer_preserving_bpe(tokenizer, directory):
    source_bpe = os.path.abspath(tokenizer.merges_file)
    target_bpe = os.path.abspath(os.path.join(directory, "bpe.codes"))
    if os.path.normcase(source_bpe) == os.path.normcase(target_bpe):
        raise ValueError("Folder keluaran tokenizer harus berbeda dari sumber.")
    tokenizer.save_pretrained(directory)
    shutil.copyfile(source_bpe, target_bpe)

# ----------------------------------------


def save_checkpoint(
    model,
    tokenizer,
    epoch,
    validation_loss,
    checkpoint_dir,
):
    os.makedirs(checkpoint_dir, exist_ok=True)

    model_dir = os.path.join(
        checkpoint_dir,
        f"epoch_{epoch}"
    )

    os.makedirs(model_dir, exist_ok=True)

    model.save_pretrained(model_dir)
    # tokenizer.save_pretrained(model_dir)
    # tambahan
    save_tokenizer_preserving_bpe(tokenizer, model_dir)

    metadata = {
        "epoch": epoch,
        "validation_loss": validation_loss,
        "saved_at": datetime.now().isoformat(),
        "model_name": MODEL_NAME,
        "max_length": MAX_LENGTH,
        "mlm_probability": MLM_PROBABILITY,
    }

    with open(
        os.path.join(model_dir, "training_metadata.json"),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=4)

    print(f"Checkpoint tersimpan: {model_dir}")


# ============================================================
# 5. VALIDATION
# ============================================================

# tambahan
def evaluate(model, dataloader, device):
    was_training = model.training
    cuda_devices = (
        list(range(torch.cuda.device_count()))
        if torch.cuda.is_available()
        else []
    )

    try:
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(777)

            if cuda_devices:
                torch.cuda.manual_seed_all(777)

            model.eval()
            total_loss = 0.0
            total_batches = 0

            with torch.no_grad():
                for batch in tqdm(
                    dataloader,
                    desc="Validation",
                    leave=False,
                ):
                    batch = {
                        key: value.to(device)
                        for key, value in batch.items()
                    }

                    outputs = model(**batch)
                    total_loss += outputs.loss.item()
                    total_batches += 1

            if total_batches == 0:
                raise RuntimeError("Validation loader kosong.")

            return total_loss / total_batches

    finally:
        model.train(was_training)


# ============================================================
# 6. MAIN TRAINING
# ============================================================

def main():

    set_seed(SEED)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 65)
    print("BERTWEET DOMAIN-ADAPTIVE PRE-TRAINING")
    print("=" * 65)

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # --------------------------------------------------------
    # Tokenizer
    # --------------------------------------------------------

    print("\n[1] Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        normalization=True,
    )

    # --------------------------------------------------------
    # Corpus
    # --------------------------------------------------------

    print("\n[2] Loading corpus...")

    raw_texts = load_corpus(CORPUS_PATH)
    texts = []
    seen_normalized = set()

    for text in raw_texts:
        normalized = tokenizer.normalizeTweet(text)

        if normalized and normalized not in seen_normalized:
            seen_normalized.add(normalized)
            texts.append(text)

    train_texts, validation_texts = split_dataset(texts)

    print("Total tweets:", len(texts))
    print("Training:", len(train_texts))
    print("Validation:", len(validation_texts))

    # --------------------------------------------------------
    # Dataset dan DataLoader
    # --------------------------------------------------------

    print("\n[3] Preparing DataLoader...")

    train_dataset = TweetDataset(
        train_texts,
        tokenizer,
    )

    validation_dataset = TweetDataset(
        validation_texts,
        tokenizer,
    )

    
    train_collator = SafeMLMCollator(
        tokenizer=tokenizer,
        mlm_probability=MLM_PROBABILITY,
    )

    validation_collator = SafeMLMCollator(
        tokenizer=tokenizer,
        mlm_probability=MLM_PROBABILITY,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=train_collator,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=validation_collator,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    print("\n[4] Loading BERTweet MLM model...")

    model = AutoModelForMaskedLM.from_pretrained(
        MODEL_NAME
    )

    model.config.use_cache = False

    model.gradient_checkpointing_enable()

    model.to(DEVICE)

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        betas=ADAM_BETAS,
        eps=ADAM_EPSILON,
        weight_decay=WEIGHT_DECAY,
        foreach=False,
    )

    # --------------------------------------------------------
    # Scheduler
    # --------------------------------------------------------

    updates_per_epoch = math.ceil(
        len(train_loader) / GRADIENT_ACCUMULATION_STEPS
    )

    total_training_steps = updates_per_epoch * EPOCHS

    warmup_steps = int(
        total_training_steps * WARMUP_RATIO
    )

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        # enabled=(DEVICE.type == "cuda"),
        enabled=False,
    )

    print("\n[5] Training configuration")

    print("Batch size:", BATCH_SIZE)
    print("Gradient accumulation:", GRADIENT_ACCUMULATION_STEPS)
    print("Effective batch size:", BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS)
    print("Epochs:", EPOCHS)
    print("Learning rate:", LEARNING_RATE)
    print("Weight decay:", WEIGHT_DECAY)
    print("Total optimizer steps:", total_training_steps)
    print("Warmup steps:", warmup_steps)
    # print("FP16:", DEVICE.type == "cuda")
    print("FP16: False (FP32 training)")

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    best_validation_loss = float("inf")
    history = []

    epochs_without_improvement = 0

    for epoch in range(EPOCHS):

        print("\n" + "=" * 65)
        print(f"EPOCH {epoch + 1}/{EPOCHS}")
        print("=" * 65)

        model.train()

        optimizer.zero_grad(set_to_none=True)

        total_train_loss = 0.0
        total_batches = 0

        progress = tqdm(
            enumerate(train_loader),
            total=len(train_loader),
            desc=f"Training Epoch {epoch + 1}",
        )

        for step, batch in progress:

            batch = {
                key: value.to(DEVICE)
                for key, value in batch.items()
            }

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=False,
            ):

                outputs = model(**batch)

                raw_loss = outputs.loss

                group_start = (
                    step // GRADIENT_ACCUMULATION_STEPS
                ) * GRADIENT_ACCUMULATION_STEPS

                current_group_size = min(
                    GRADIENT_ACCUMULATION_STEPS,
                    len(train_loader) - group_start,
                )

                loss = raw_loss / current_group_size

            scaler.scale(loss).backward()

            total_train_loss += raw_loss.item()
            total_batches += 1

            is_accumulation_step = (
                (step + 1) % GRADIENT_ACCUMULATION_STEPS == 0
            )

            is_last_batch = (
                step + 1 == len(train_loader)
            )

            if is_accumulation_step or is_last_batch:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                )
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                new_scale = scaler.get_scale()
                if new_scale >= old_scale:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            progress.set_postfix(
                loss=f"{raw_loss.item():.4f}",
                lr=f"{scheduler.get_last_lr()[0]:.2e}",
            )

        average_train_loss = (
            total_train_loss / total_batches
        )

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        print("\nMenghitung validation loss...")

        validation_loss = evaluate(
            model,
            validation_loader,
            DEVICE,
        )

        print(f"Train Loss      : {average_train_loss:.4f}")
        print(f"Validation Loss : {validation_loss:.4f}")

        if not math.isfinite(average_train_loss):
            raise RuntimeError(
                f"Train loss tidak valid pada epoch {epoch + 1}: "
                f"{average_train_loss}"
            )

        if not math.isfinite(validation_loss):
            raise RuntimeError(
                f"Validation loss tidak valid pada epoch {epoch + 1}: "
                f"{validation_loss}"
            )

        # ----------------------------------------------------
        # Save checkpoint
        # ----------------------------------------------------

        save_checkpoint(
            model,
            tokenizer,
            epoch + 1,
            validation_loss,
            CHECKPOINT_DIR,
        )

        # --------------------------------------------------------
        # Save best model dan Early Stopping
        # --------------------------------------------------------

        if validation_loss < best_validation_loss - MIN_DELTA:

            best_validation_loss = validation_loss
            epochs_without_improvement = 0

            model.save_pretrained(BEST_MODEL_DIR)
            # tokenizer.save_pretrained(BEST_MODEL_DIR)
            # tambahan
            save_tokenizer_preserving_bpe(tokenizer, BEST_MODEL_DIR)

            print("\nBest model diperbarui.")

        else:

            epochs_without_improvement += 1

            print(
                "Validation loss tidak membaik. "
                f"Counter: {epochs_without_improvement}/"
                f"{EARLY_STOPPING_PATIENCE}"
            )

        # --------------------------------------------------------
        # Save training history
        # --------------------------------------------------------

        history.append({
            "epoch": epoch + 1,
            "train_loss": average_train_loss,
            "validation_loss": validation_loss,
            "learning_rate": scheduler.get_last_lr()[0],
        })

        with open(
            os.path.join(OUTPUT_DIR, "training_history.json"),
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(history, file, indent=4)


        # --------------------------------------------------------
        # Early stopping check
        # --------------------------------------------------------

        if (
            USE_EARLY_STOPPING
            and epochs_without_improvement >= EARLY_STOPPING_PATIENCE
        ):

            print("\nEarly stopping aktif.")
            print(
                "Training dihentikan karena validation loss "
                "tidak membaik."
            )

            break

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    report = {
        "model": MODEL_NAME,
        "seed": SEED,
        "normalization": True,
        "adam_betas": list(ADAM_BETAS),
        "adam_epsilon": ADAM_EPSILON,
        "warmup_ratio": WARMUP_RATIO,
        "early_stopping_enabled": USE_EARLY_STOPPING,
        "raw_corpus_tweets": len(raw_texts),
        "minimum_one_mlm_target_per_tweet": True,
        "checkpoint_selection": "lowest_validation_mlm_loss",
        "dataset": "CrisisLexT26",
        "total_tweets": len(texts),
        "training_tweets": len(train_texts),
        "validation_tweets": len(validation_texts),
        "max_epochs": EPOCHS,
        "completed_epochs": len(history),
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
        "effective_batch_size": BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS,
        "weight_decay": WEIGHT_DECAY,
        "warmup_ratio": WARMUP_RATIO,
        "max_length": MAX_LENGTH,
        "mlm_probability": MLM_PROBABILITY,
        "best_validation_loss": best_validation_loss,
        "best_model_path": BEST_MODEL_DIR,
        "history": history,
    }

    with open(
        os.path.join(OUTPUT_DIR, "training_report.json"),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 65)
    print("DAPT TRAINING SELESAI")
    print("=" * 65)

    print("Best validation loss:", best_validation_loss)
    print("Best model:", BEST_MODEL_DIR)
    print("Training report:", os.path.join(OUTPUT_DIR, "training_report.json"))


if __name__ == "__main__":
    main()

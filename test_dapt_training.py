
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForMaskedLM,
    DataCollatorForLanguageModeling,
)

# ==========================================
# KONFIGURASI SMOKE TEST
# ==========================================
MODEL_NAME = "vinai/bertweet-base"
CORPUS_PATH = "data/processed/crisislext26_mlm.txt"

MAX_LENGTH = 128
BATCH_SIZE = 1
MLM_PROBABILITY = 0.15
TEST_STEPS = 3

DEVICE = torch.device("cuda")

# ==========================================
# DATASET
# ==========================================
class TweetDataset(Dataset):
    def __init__(self, path, tokenizer):
        with open(path, "r", encoding="utf-8") as f:
            self.texts = [
                line.strip()
                for line in f
                if line.strip()
            ]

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


def main():
    print("=" * 55)
    print("BERTWEET DAPT - SMOKE TEST")
    print("=" * 55)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA tidak tersedia.")

    torch.cuda.empty_cache()

    print("GPU:", torch.cuda.get_device_name(0))

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Model MLM
    model = AutoModelForMaskedLM.from_pretrained(MODEL_NAME)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.to(DEVICE)
    model.train()

    # Dataset
    dataset = TweetDataset(CORPUS_PATH, tokenizer)

    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=MLM_PROBABILITY,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collator,
        num_workers=0,
    )

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=5e-5,
        weight_decay=0.01,
        foreach=False,
    )

    scaler = torch.amp.GradScaler("cuda")

    print("Jumlah tweet:", len(dataset))
    print("Batch size:", BATCH_SIZE)
    print("Sequence length:", MAX_LENGTH)
    print("Gradient checkpointing: aktif")
    print("FP16: aktif")
    print("\nMemulai smoke test...\n")

    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader):
        if step >= TEST_STEPS:
            break

        batch = {
            key: value.to(DEVICE)
            for key, value in batch.items()
        }

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
        ):
            outputs = model(**batch)
            loss = outputs.loss / TEST_STEPS

        scaler.scale(loss).backward()

        print(
            f"Micro-batch {step + 1}/{TEST_STEPS} | "
            f"Loss: {loss.item() * TEST_STEPS:.4f}"
        )

    scaler.step(optimizer)
    scaler.update()

    torch.cuda.synchronize()

    allocated = torch.cuda.max_memory_allocated() / 1024**3
    reserved = torch.cuda.max_memory_reserved() / 1024**3

    print("\n" + "=" * 55)
    print("SMOKE TEST BERHASIL")
    print("=" * 55)
    print(f"Peak VRAM allocated: {allocated:.2f} GB")
    print(f"Peak VRAM reserved : {reserved:.2f} GB")
    print("Forward pass       : OK")
    print("Backward pass      : OK")
    print("Optimizer step     : OK")

    del model, optimizer, scaler, loader, dataset
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

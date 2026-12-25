
import torch
from types import SimpleNamespace

from openbioner.models.transformers_ner import load_bert_model
from openbioner.backbones.factory import load_backbone_tokenizer


# =====================================================
# 1. CONFIGURATION
# =====================================================

BACKBONE = "crisisbert"
NUM_ENTITY_TYPES = 10

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

args = SimpleNamespace(
    model_type="BertTaggerMultiClass",
    backbone=BACKBONE,
    output_dir="__test_no_checkpoint__",
    checkpoint="__test_no_checkpoint__",
    linear_dropout=0.1,
    no_cuda=not torch.cuda.is_available(),
    device=device,
    entity_descriptions_mode="default",
    dataset="humaid",
    mode=""
)


# =====================================================
# 2. LOAD CRISISBERT AND TOKENIZER
# =====================================================

print("\n========== LOAD CRISISBERT ==========")

tokenizer = load_backbone_tokenizer(BACKBONE)

model = load_bert_model(
    args,
    num_classes=NUM_ENTITY_TYPES + 1
)

model.eval()

print("Backbone:", BACKBONE)
print("Model:", type(model).__name__)
print("Tokenizer:", type(tokenizer).__name__)
print("Device:", device)
print("Hidden size:", model.bert.config.dim if hasattr(
    model.bert.config, "dim"
) else model.bert.config.hidden_size)

# =====================================================
# PARAMETER COUNT
# =====================================================

total_params = sum(
    p.numel() for p in model.parameters()
)

trainable_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

encoder_params = sum(
    p.numel() for p in model.bert.parameters()
)

print("\n========== PARAMETER COUNT ==========")

print(f"Encoder parameters: {encoder_params:,}")
print(f"Total model parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")

print(f"Encoder: {encoder_params / 1e6:.3f} Million")
print(f"Total: {total_params / 1e6:.3f} Million")


# =====================================================
# 3. PREPARE TEST DATA
# =====================================================

premises = [
    "Flood victims need clean water and food",
    "Residents were evacuated after the earthquake"
]

descriptions = [
    "People affected by a disaster",
    "Locations affected by a disaster",
    "Organizations providing humanitarian assistance",
    "Medical supplies and equipment",
    "Food and water resources",
    "Shelter and accommodation",
    "Transportation and logistics",
    "Disaster-related incidents",
    "Warnings and safety advice",
    "Humanitarian needs and services"
]

cls_token = tokenizer.cls_token
sep_token = tokenizer.sep_token
pad_token_id = tokenizer.pad_token_id

assert cls_token is not None, "Tokenizer has no CLS token"
assert sep_token is not None, "Tokenizer has no SEP token"
assert pad_token_id is not None, "Tokenizer has no PAD token"

# Tokenize using the same pair structure as the dataloader.
premise_tokens = [
    tokenizer.tokenize(text)
    for text in premises
]

description_tokens = [
    tokenizer.tokenize(text)
    for text in descriptions
]

all_sequences = []

# First input: premise-only representation
premise_only_batch = []

for tokens in premise_tokens:
    sequence = (
        [cls_token] +
        tokens +
        [sep_token]
    )
    premise_only_batch.append(
        tokenizer.convert_tokens_to_ids(sequence)
    )

all_sequences.append(premise_only_batch)

# Remaining inputs: premise-description pairs
for description in description_tokens:

    batch_sequences = []

    for premise in premise_tokens:

        sequence = (
            [cls_token] +
            premise +
            [sep_token, sep_token] +
            description +
            [sep_token]
        )

        batch_sequences.append(
            tokenizer.convert_tokens_to_ids(sequence)
        )

    all_sequences.append(batch_sequences)


# =====================================================
# 4. PADDING AND TENSOR CONSTRUCTION
# =====================================================

batch_size = len(premises)
num_inputs = len(all_sequences)

max_length = max(
    len(sequence)
    for group in all_sequences
    for sequence in group
)

input_ids = []
attention_masks = []
token_type_ids = []

for group in all_sequences:

    ids_batch = []
    masks_batch = []
    types_batch = []

    for sequence in group:

        padding_length = max_length - len(sequence)

        ids = sequence + [pad_token_id] * padding_length
        mask = [1] * len(sequence) + [0] * padding_length
        types = [0] * max_length

        ids_batch.append(ids)
        masks_batch.append(mask)
        types_batch.append(types)

    input_ids.append(ids_batch)
    attention_masks.append(masks_batch)
    token_type_ids.append(types_batch)


# SEP index: position of the first SEP in premise-only input
sep_indices = []

for sequence in premise_only_batch:
    sep_indices.append(
        sequence.index(tokenizer.sep_token_id)
    )


input_ids = torch.tensor(
    input_ids, dtype=torch.long, device=device
)

attention_masks = torch.tensor(
    attention_masks, dtype=torch.long, device=device
)

token_type_ids = torch.tensor(
    token_type_ids, dtype=torch.long, device=device
)

sep_index = torch.tensor(
    sep_indices, dtype=torch.long, device=device
)

max_sep = int(sep_index.max().item())

seq_mask = torch.ones(
    (batch_size, max_sep),
    dtype=torch.uint8,
    device=device
)

split = torch.tensor(0, dtype=torch.long, device=device)


# =====================================================
# 5. INPUT CHECK
# =====================================================

print("\n========== INPUT CHECK ==========")

print("Number of inputs:", num_inputs)
print("Batch size:", batch_size)
print("Maximum sequence length:", max_length)
print("Input IDs shape:", tuple(input_ids.shape))
print("Attention mask shape:", tuple(attention_masks.shape))
print("Token type IDs shape:", tuple(token_type_ids.shape))
print("SEP indices:", sep_index.tolist())

assert max_length <= model.bert.config.max_position_embeddings, (
    "Input exceeds backbone maximum position embeddings"
)

assert input_ids.shape == attention_masks.shape
assert input_ids.shape == token_type_ids.shape


# =====================================================
# 6. FORWARD PASS
# =====================================================

print("\n========== FORWARD PASS ==========")

try:
    with torch.no_grad():

        logits, loss = model(
            input_ids=input_ids,
            attention_mask=attention_masks,
            token_type_ids=token_type_ids,
            sep_index=sep_index,
            seq_mask=seq_mask,
            split=split,
            labels=None
        )

    print("Forward pass successful!")

except Exception as error:
    print("FORWARD PASS FAILED")
    raise error


# =====================================================
# 7. OUTPUT CHECK
# =====================================================

print("\n========== SMOKE TEST RESULT ==========")

print("Logits shape:", tuple(logits.shape))
print("Loss:", loss)

print(
    "All logits finite:",
    torch.isfinite(logits).all().item()
)

print("Expected batch size:", batch_size)
print("Expected sequence length:", max_sep)
print("Expected classes:", NUM_ENTITY_TYPES + 1)

assert logits.shape[0] == batch_size
assert logits.shape[1] == max_sep
assert logits.shape[2] == NUM_ENTITY_TYPES + 1
assert torch.isfinite(logits).all()

print("\nCRISISBERT SMOKE TEST PASSED!")


import torch
from types import SimpleNamespace

from openbioner.models.transformers_ner import load_bert_model
from openbioner.backbones.bertweet import load_tokenizer


# =====================================================
# 1. CONFIGURATION
# =====================================================

args = SimpleNamespace(
    model_type="BertTaggerMultiClass",
    model_id="vinai/bertweet-base",
    output_dir="__test_no_checkpoint__",
    checkpoint="__test_no_checkpoint__",
    linear_dropout=0.1,
    no_cuda=False,
    entity_descriptions_mode="default",
    dataset="HUMAID-NER",
    mode=""
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =====================================================
# 2. LOAD MODEL AND TOKENIZER
# =====================================================

print("Loading BERTweet model...")

model = load_bert_model(args, num_classes=10)
tokenizer = load_tokenizer()

model.eval()

print("Model loaded:", type(model).__name__)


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

# First input: premise-only
# Remaining inputs: premise-description pairs

all_sequences = []

# Combine all premise-only sequences into ONE batch
premise_only_batch = []

for premise in premises:
    sequence = tokenizer(
        premise,
        add_special_tokens=True
    )["input_ids"]

    premise_only_batch.append(sequence)

all_sequences.append(premise_only_batch)

# Create premise-description pairs
for description in descriptions:
    batch_sequences = []

    for premise in premises:
        sequence = tokenizer(
            premise,
            description,
            add_special_tokens=True
        )["input_ids"]

        batch_sequences.append(sequence)

    all_sequences.append(batch_sequences)


# =====================================================
# 4. PADDING AND TENSOR CONSTRUCTION
# =====================================================

batch_size = len(premises)
num_inputs = len(all_sequences)

# Find the longest sequence across all inputs
max_length = max(
    len(seq)
    for item in all_sequences
    for seq in item
)

pad_id = tokenizer.pad_token_id

input_ids = []
attention_masks = []
token_type_ids = []

sep_indices = []

for premise in premises:
    premise_ids = tokenizer(
        premise,
        add_special_tokens=True
    )["input_ids"]

    # Position of the first SEP token
    sep_indices.append(
        premise_ids.index(tokenizer.sep_token_id)
    )


# Pad all inputs to the same sequence length
for item in all_sequences:

    ids_batch = []
    masks_batch = []
    types_batch = []

    for sequence in item:

        padding_length = max_length - len(sequence)

        ids = sequence + [pad_id] * padding_length
        mask = [1] * len(sequence) + [0] * padding_length
        types = [0] * max_length

        ids_batch.append(ids)
        masks_batch.append(mask)
        types_batch.append(types)

    input_ids.append(ids_batch)
    attention_masks.append(masks_batch)
    token_type_ids.append(types_batch)


# Convert to tensors
input_ids = torch.tensor(input_ids, dtype=torch.long).to(device)
attention_masks = torch.tensor(attention_masks, dtype=torch.long).to(device)
token_type_ids = torch.tensor(token_type_ids, dtype=torch.long).to(device)

sep_index = torch.tensor(sep_indices, dtype=torch.long).to(device)

max_sep = max(sep_indices)

seq_mask = torch.ones(
    (batch_size, max_sep),
    dtype=torch.uint8,
    device=device
)

split = torch.tensor(0, dtype=torch.long, device=device)


# =====================================================
# 5. CHECK INPUT SHAPES
# =====================================================

print("\n========== INPUT CHECK ==========")

print("Number of inputs:", num_inputs)
print("Batch size:", batch_size)
print("Maximum sequence length:", max_length)

print("Input IDs shape:", tuple(input_ids.shape))
print("Attention mask shape:", tuple(attention_masks.shape))
print("Token type IDs shape:", tuple(token_type_ids.shape))

print("SEP indices:", sep_index.tolist())
print("Sequence mask shape:", tuple(seq_mask.shape))


# =====================================================
# 6. FORWARD PASS
# =====================================================

print("\nRunning forward pass...")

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


# =====================================================
# 7. CHECK OUTPUT
# =====================================================

print("\n========== FORWARD TEST RESULT ==========")

print("Input shape:", tuple(input_ids.shape))
print("Attention mask shape:", tuple(attention_masks.shape))
print("SEP indices:", sep_index.tolist())

print("Logits shape:", tuple(logits.shape))
print("Loss:", loss)

print("All logits finite:", torch.isfinite(logits).all().item())

print("Expected batch size:", batch_size)
print("Expected sequence length:", max_sep)
print("Expected output classes:", len(descriptions) + 1)

print("\nForward test completed.")

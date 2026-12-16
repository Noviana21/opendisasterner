
# import torch
# from transformers import BitsAndBytesConfig

# print("CUDA available:", torch.cuda.is_available())
# print("GPU:", torch.cuda.get_device_name(0))

# quantization_config = BitsAndBytesConfig(
#     load_in_4bit=True,
#     bnb_4bit_quant_type="nf4",
#     bnb_4bit_use_double_quant=True,
#     bnb_4bit_compute_dtype=torch.float16
# )

# print("\nQuantization configuration:")
# print(quantization_config)

# print("\n4-bit NF4 configuration berhasil dibuat!")

from transformers import AutoConfig, AutoTokenizer

model_id = "vinai/bertweet-base"

config = AutoConfig.from_pretrained(model_id)
tokenizer = AutoTokenizer.from_pretrained(
    model_id,
    normalization=True
)

print("Model:", model_id)
print("Model type:", config.model_type)
print("Hidden size:", config.hidden_size)
print("Max position embeddings:", config.max_position_embeddings)
print("Type vocab size:", config.type_vocab_size)
print("Pad token ID:", config.pad_token_id)
print("CLS token:", tokenizer.cls_token)
print("SEP token:", tokenizer.sep_token)
print("MASK token:", tokenizer.mask_token)
print("PAD token:", tokenizer.pad_token)
print("Tokenizer model max length:", tokenizer.model_max_length)


from transformers import AutoTokenizer
from openbioner.models.entity_descriptions import get_entity_descriptions_negative

model_id = "vinai/bertweet-base"

tokenizer = AutoTokenizer.from_pretrained(
    model_id,
    normalization=True
)

entity_labels, entity_descriptions = get_entity_descriptions_negative(
    mode="annotation_guidelines",
    dataset="humaid",
    split="train",
    filter_classes=False,
    entity_description_path="./data/HUMAID-NER",
    setting="zero-shot"
)

print("=== PANJANG DESKRIPSI ENTITY ===")

for label, description in zip(entity_labels, entity_descriptions):
    tokens = tokenizer.tokenize(description)

    print(f"{label:20s} | {len(tokens):3d} tokens | {description}")

print("\n=== BATAS SEQUENCE ===")
print("Max position embeddings:", 130)
print("Maksimum token non-padding:", 128)
print("Special tokens dalam format input:", 4)
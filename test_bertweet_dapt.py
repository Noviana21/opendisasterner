
import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM

MODEL_PATH = "models/bertweet_dapt_v2/best"

print("Memuat tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

print("Memuat model...")
model = AutoModelForMaskedLM.from_pretrained(MODEL_PATH)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

text = "Flood victims urgently need food and clean water."

inputs = tokenizer(
    text,
    return_tensors="pt",
    truncation=True,
    max_length=128
).to(device)

with torch.no_grad():
    outputs = model(**inputs)

print("\n========== HASIL TEST ==========")
print("Device:", device)
print("Input:", text)
print("Logits shape:", outputs.logits.shape)
print("Loss:", outputs.loss)
print("Model berhasil dimuat!")

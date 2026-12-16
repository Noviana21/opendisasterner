
from transformers import AutoTokenizer, AutoModel


# Hugging Face checkpoint
MODEL_ID = "crisistransformers/CT-M1-Complete"


def load_tokenizer():
    """
    Load tokenizer CrisisTransformer.
    Tokenizer menggunakan konfigurasi tokenizer
    yang disediakan oleh checkpoint.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID
    )

    return tokenizer


def load_encoder():
    """
    Load pretrained CrisisTransformer sebagai encoder.
    Language modeling head tidak digunakan
    dalam Cross-Encoder.
    """
    encoder = AutoModel.from_pretrained(
        MODEL_ID
    )

    return encoder


def get_hidden_size(encoder):
    """
    Mengambil dimensi hidden size dari konfigurasi encoder.
    """
    return encoder.config.hidden_size

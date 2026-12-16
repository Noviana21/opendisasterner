
from transformers import AutoTokenizer, AutoModel


# Hugging Face checkpoint
MODEL_ID = "vinai/bertweet-base"


def load_tokenizer():
    """
    Load tokenizer khusus BERTweet.
    Normalization mengikuti preprocessing tweet BERTweet.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        normalization=True
    )

    return tokenizer


def load_encoder():
    """
    Load pretrained BERTweet sebagai encoder.
    Language modeling head tidak digunakan dalam Cross-Encoder.
    """
    encoder = AutoModel.from_pretrained(MODEL_ID)

    return encoder


def get_hidden_size(encoder):
    """
    Mengambil dimensi hidden size dari konfigurasi encoder.
    """
    return encoder.config.hidden_size

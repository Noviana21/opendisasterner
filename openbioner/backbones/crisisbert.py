from pathlib import Path
from transformers import AutoTokenizer, AutoModel


# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# CrisisBERT checkpoint
MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "crisisbert"
    / "trial_2"
)


def load_tokenizer():
    """
    Load tokenizer saved with the selected CrisisBERT trial.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH)
    )

    return tokenizer


def load_encoder():
    """
    Load the DistilBERT encoder fine-tuned by CrisisBERT.
    The 37-class sequence classification head is not used
    in the OpenDisasterNER Cross-Encoder.
    """
    encoder = AutoModel.from_pretrained(
        str(MODEL_PATH)
    )

    return encoder


def get_hidden_size(encoder):
    """
    Retrieve hidden size from encoder configuration.
    """
    hidden_size = getattr(
        encoder.config,
        "hidden_size",
        getattr(encoder.config, "dim", None)
    )

    if hidden_size is None:
        raise ValueError(
            "Hidden size tidak ditemukan pada konfigurasi encoder."
        )

    return hidden_size
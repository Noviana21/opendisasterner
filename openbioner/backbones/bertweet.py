from pathlib import Path
from transformers import AutoTokenizer, AutoModel


# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# BERTweet DAPT best checkpoint
MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "bertweet_dapt_v2"
    / "best"
)


def load_tokenizer():
    """
    Load tokenizer BERTweet hasil DAPT.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH),
        normalization=True,
        local_files_only=True
    )

    return tokenizer


def load_encoder():
    """
    Load BERTweet encoder hasil DAPT.
    """
    encoder = AutoModel.from_pretrained(
        str(MODEL_PATH),
        local_files_only=True
    )

    return encoder


def get_hidden_size(encoder):
    return encoder.config.hidden_size
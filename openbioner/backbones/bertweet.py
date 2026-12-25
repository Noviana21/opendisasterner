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

    merge_pairs = []

    for line in (MODEL_PATH / "bpe.codes").read_text(
        encoding="utf-8"
    ).splitlines():
        parts = line.split()
        # Baris merge hashtag juga valid; hanya lewati baris kosong.
        if not parts:
            continue
        if len(parts) not in (2, 3):
            raise ValueError(f"Format BPE tidak valid: {line!r}")
        merge_pairs.append(tuple(parts[:2]))

    tokenizer.bpe_ranks = {
        pair: rank for rank, pair in enumerate(merge_pairs)
    }
    tokenizer.cache.clear()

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
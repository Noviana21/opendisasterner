# ini di-comment

# from openbioner.backbones.bertweet import load_encoder


# def load_backbone(backbone_name):
#     """
#     Load encoder based on selected backbone.
#     """

#     if backbone_name == "bertweet":
#         return load_encoder()

#     raise ValueError(
#         f"Unsupported backbone: {backbone_name}"
#     )

# -----------------------------------------------------------------------------------------------------

# tambahan
from openbioner.backbones.bertweet import (
    load_encoder as load_bertweet_encoder,
    load_tokenizer as load_bertweet_tokenizer,
)

from openbioner.backbones.crisistransformer import (
    load_encoder as load_crisistransformer_encoder,
    load_tokenizer as load_crisistransformer_tokenizer,
)

from openbioner.backbones.crisisbert import (
    load_encoder as load_crisisbert_encoder,
    load_tokenizer as load_crisisbert_tokenizer,
)

BACKBONES = {
    "bertweet": {
        "encoder": load_bertweet_encoder,
        "tokenizer": load_bertweet_tokenizer,
    },
    "crisistransformer": {
        "encoder": load_crisistransformer_encoder,
        "tokenizer": load_crisistransformer_tokenizer,
    },
    "crisisbert": {
        "encoder": load_crisisbert_encoder,
        "tokenizer": load_crisisbert_tokenizer,
    },
}

def load_backbone(backbone_name):
    if backbone_name not in BACKBONES:
        raise ValueError(
            f"Unsupported backbone: {backbone_name}"
        )

    return BACKBONES[backbone_name]["encoder"]()

def load_backbone_tokenizer(backbone_name):
    if backbone_name not in BACKBONES:
        raise ValueError(
            f"Unsupported backbone: {backbone_name}"
        )

    return BACKBONES[backbone_name]["tokenizer"]()
# -----------------------------------------------------------------------------------------------------
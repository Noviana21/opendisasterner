
from openbioner.backbones.bertweet import load_encoder


def load_backbone(backbone_name):
    """
    Load encoder based on selected backbone.
    """

    if backbone_name == "bertweet":
        return load_encoder()

    raise ValueError(
        f"Unsupported backbone: {backbone_name}"
    )

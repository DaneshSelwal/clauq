"""Optional TensorFlow models of the study (``pip install "clauq[models]"``).

The single-head backbones are exported here. Further modules:
:mod:`clauq.models.training`, :mod:`clauq.models.multihead` and
:mod:`clauq.models.dapm`.
"""

from .backbones import (
    ALEXNET_CFG,
    GlobalFilterLayer,
    PatchEncoderWithCLS,
    PatchExtractor,
    PatchPositionEncoder,
    build_alexnet,
    build_gfnet,
    build_model,
    build_vit_unet_singlehead,
    gf_block,
    transformer_block,
)

__all__ = [
    "ALEXNET_CFG",
    "GlobalFilterLayer",
    "PatchEncoderWithCLS",
    "PatchExtractor",
    "PatchPositionEncoder",
    "build_alexnet",
    "build_gfnet",
    "build_model",
    "build_vit_unet_singlehead",
    "gf_block",
    "transformer_block",
]

"""Old import path, kept for code written for clauq 0.2. Use clauq.models.multihead."""

import warnings

from .models.multihead import (
    BATCH_SIZE,
    CUSTOM_OBJECTS,
    EPOCHS,
    GF_MLP,
    HEADS,
    GF_Block,
    GF_DropPath,
    GF_Expand_Dims,
    GF_GlobalFilter,
    GF_PatchEncoder,
    GF_Patches,
    ViT_Class_Token_Norm,
    ViT_PatchEncoder,
    ViT_Patches,
    ViT_TransFormer,
    ViT_TransFormer_Block,
    ViT_Weighted_add,
    build_multihead,
    head_probabilities,
    load_multihead,
    train_multihead,
)

warnings.warn(
    "clauq.multihead has moved; use clauq.models.multihead",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "BATCH_SIZE",
    "CUSTOM_OBJECTS",
    "EPOCHS",
    "GF_MLP",
    "HEADS",
    "GF_Block",
    "GF_DropPath",
    "GF_Expand_Dims",
    "GF_GlobalFilter",
    "GF_PatchEncoder",
    "GF_Patches",
    "ViT_Class_Token_Norm",
    "ViT_PatchEncoder",
    "ViT_Patches",
    "ViT_TransFormer",
    "ViT_TransFormer_Block",
    "ViT_Weighted_add",
    "build_multihead",
    "head_probabilities",
    "load_multihead",
    "train_multihead",
]

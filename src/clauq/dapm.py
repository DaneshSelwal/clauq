"""Old import path, kept for code written for clauq 0.2. Use clauq.models.dapm."""

import warnings

from .models.dapm import (
    DAPM,
    DEFAULTS,
    PARTS,
    TARGET_DIFFUSION_WEIGHT,
    WEIGHTS,
    GradientReversal,
    Sampling,
    beta_schedule,
    build_classifier,
    build_decoder,
    build_diffusion,
    build_discriminator,
    build_encoder,
    feature_extractor,
)

warnings.warn(
    "clauq.dapm has moved; use clauq.models.dapm",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "DAPM",
    "DEFAULTS",
    "PARTS",
    "TARGET_DIFFUSION_WEIGHT",
    "WEIGHTS",
    "GradientReversal",
    "Sampling",
    "beta_schedule",
    "build_classifier",
    "build_decoder",
    "build_diffusion",
    "build_discriminator",
    "build_encoder",
    "feature_extractor",
]

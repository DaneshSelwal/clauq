"""Old import path, kept for code written for clauq 0.2. Use clauq.models.training."""

import warnings

from .models.backbones import (
    build_model,
)
from .models.training import (
    ALEXNET_LR,
    BATCH_SIZE,
    CREDIT_LEARNING_RATE,
    EPOCHS,
    LEARNING_RATE,
    compile_study,
    credit_predict,
    credit_student,
    member_probabilities,
    seed_everything,
    train_backbone,
    train_credit,
    train_ensemble,
)

warnings.warn(
    "clauq.training has moved; use clauq.models.training",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "ALEXNET_LR",
    "BATCH_SIZE",
    "CREDIT_LEARNING_RATE",
    "EPOCHS",
    "LEARNING_RATE",
    "build_model",
    "compile_study",
    "credit_predict",
    "credit_student",
    "member_probabilities",
    "seed_everything",
    "train_backbone",
    "train_credit",
    "train_ensemble",
]

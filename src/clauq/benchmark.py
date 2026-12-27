"""Old import path, kept for code written for clauq 0.2. Use clauq.pipeline.compare and clauq.conformal.clustered_sets."""

import warnings

from ._validation import (
    indices,
    probabilities,
)
from .conformal import (
    clustered_sets,
    conformal_sets,
)
from .metrics import (
    classification_report,
    set_report,
)
from .pipeline import (
    compare,
)

warnings.warn(
    "clauq.benchmark has moved; use clauq.pipeline.compare and clauq.conformal.clustered_sets",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "classification_report",
    "clustered_sets",
    "compare",
    "conformal_sets",
    "indices",
    "probabilities",
    "set_report",
]

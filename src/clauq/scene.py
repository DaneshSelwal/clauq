"""Old import path, kept for code written for clauq 0.2. Use clauq.spatial.evaluate_scene."""

import warnings

from .conformal import (
    quantile,
)
from .metrics import (
    classification_report,
    set_report,
)
from .spatial.scene import (
    evaluate_scene,
    main,
)
from .spatial.smoothing import (
    sacp_scores,
    spatial_scores,
)

warnings.warn(
    "clauq.scene has moved; use clauq.spatial.evaluate_scene",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "classification_report",
    "evaluate_scene",
    "main",
    "quantile",
    "sacp_scores",
    "set_report",
    "spatial_scores",
]

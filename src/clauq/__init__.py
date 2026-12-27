"""Prediction sets and uncertainty estimates for probabilistic classifiers.

Subpackages: ``conformal`` (scores, thresholds and prediction sets), ``ensemble``
(uncertainty from several predictions), ``spatial`` (scene maps), ``metrics``,
``pipeline`` (settings, runs and comparison) and ``models`` (optional TensorFlow
models and training, imported only on request).

Every uncertainty method follows :class:`UncertaintyMethod`.
"""

from . import conformal, ensemble, metrics, pipeline, spatial
from ._base import (
    CalibratedMethod,
    UncertaintyMethod,
    UncertaintyResult,
    available_methods,
    get_method,
)
from ._version import __version__

__all__ = [
    "CalibratedMethod",
    "UncertaintyMethod",
    "UncertaintyResult",
    "__version__",
    "available_methods",
    "conformal",
    "ensemble",
    "get_method",
    "metrics",
    "pipeline",
    "spatial",
]

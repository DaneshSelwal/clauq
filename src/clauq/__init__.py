"""Prediction sets and uncertainty estimates for probabilistic classifiers.

Subpackages: ``conformal`` (scores, thresholds and prediction sets), ``ensemble``
(uncertainty from several predictions), ``spatial`` (scene maps), ``metrics``,
``pipeline`` (settings, runs and comparison) and ``models`` (optional TensorFlow
models and training, imported only on request).

Every uncertainty method follows :class:`UncertaintyMethod`.
"""

from importlib import import_module
from typing import TYPE_CHECKING

from ._version import __version__

if TYPE_CHECKING:
    from . import conformal, ensemble, metrics, pipeline, spatial
    from ._base import (
        CalibratedMethod,
        UncertaintyMethod,
        UncertaintyResult,
        available_methods,
        get_method,
    )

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

_SUBPACKAGES = {"conformal", "ensemble", "metrics", "pipeline", "spatial"}


# Loaded on first use. Importing scikit-learn before TensorFlow changes the last digits
# of multi-threaded training, so "import clauq" must not import it.
def __getattr__(name):
    if name in _SUBPACKAGES:
        return import_module(f"{__name__}.{name}")
    if name in __all__:
        return getattr(import_module(f"{__name__}._base"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))

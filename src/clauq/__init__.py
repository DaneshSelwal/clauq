"""Prediction sets and uncertainty estimates for probabilistic classifiers.

Submodules: ``conformal`` (scores, thresholds and the sklearn wrapper), ``metrics``,
``benchmark`` (method comparison), ``ensemble``, ``spatial`` and ``scene`` (pixel maps),
and ``models`` (optional TensorFlow backbones, imported only on request).
"""

from ._version import __version__

__all__ = ["__version__"]

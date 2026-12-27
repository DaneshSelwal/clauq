"""Scene-level tools. Spatial dependence can break exchangeability.

:func:`spatial_split` and :func:`predict_scene` prepare a scene and
:func:`evaluate_scene` maps and scores it. :class:`SmoothedConformal` and
:class:`SACP` give the same sets behind the common interface.
"""

from ..conformal import scores
from .partition import spatial_split
from .prediction import predict_scene
from .scene import SACP, SmoothedConformal, evaluate_scene
from .smoothing import sacp_scores, smooth_probabilities, spatial_scores

__all__ = [
    "SACP",
    "SmoothedConformal",
    "evaluate_scene",
    "predict_scene",
    "sacp_scores",
    "scores",
    "smooth_probabilities",
    "spatial_scores",
    "spatial_split",
]

"""Conformal prediction for class probabilities and scikit-learn classifiers.

Functions take saved probabilities: :func:`conformal_sets`, :func:`clustered_sets`,
:func:`rc3p_sets` and :func:`multi_cp`. The classes :class:`LAC`, :class:`APS`,
:class:`RAPS`, :class:`SAPS`, :class:`ClassConditional`, :class:`Clustered`,
:class:`RC3P` and :class:`MultiCP` wrap them behind one interface.
:class:`SplitConformalClassifier` also fits the classifier.
"""

from .._validation import indices, probabilities
from ._quantile import quantile
from ._scores import scores
from ._sets import conformal_sets, prediction_sets
from .classifier import SplitConformalClassifier
from .classwise import clustered_sets
from .methods import APS, LAC, RAPS, RC3P, SAPS, ClassConditional, Clustered, MultiCP
from .multihead import multi_cp
from .rc3p import rc3p_sets

__all__ = [
    "APS",
    "LAC",
    "RAPS",
    "RC3P",
    "SAPS",
    "ClassConditional",
    "Clustered",
    "MultiCP",
    "SplitConformalClassifier",
    "clustered_sets",
    "conformal_sets",
    "indices",
    "multi_cp",
    "prediction_sets",
    "probabilities",
    "quantile",
    "rc3p_sets",
    "scores",
]

"""Uncertainty from ensembles, posterior draws and distilled students.

The functions return plain dicts. :class:`EnsembleUncertainty`, :class:`FlipRate` and
:class:`Credit` give the same numbers behind the common interface.
"""

from .._validation import probabilities
from .credal import credal_sets
from .credit import credit_targets, credit_uncertainty
from .entropy import ensemble_report
from .flip import flip_rate
from .methods import Credit, EnsembleUncertainty, FlipRate

__all__ = [
    "Credit",
    "EnsembleUncertainty",
    "FlipRate",
    "credal_sets",
    "credit_targets",
    "credit_uncertainty",
    "ensemble_report",
    "flip_rate",
    "probabilities",
]

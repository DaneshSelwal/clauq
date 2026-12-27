"""Conformal methods on saved class probabilities, as classes that follow the rule."""

import numpy as np

from .._base import CalibratedMethod
from ._sets import conformal_sets
from .classwise import clustered_sets
from .multihead import multi_cp
from .rc3p import rc3p_sets


class LAC(CalibratedMethod):
    """Least ambiguous classifier: one minus the probability of the label."""

    name = "lac"

    def compute_sets(self, cal, y_cal, test, alpha):
        """Return split conformal sets with the LAC score."""
        return conformal_sets(cal, y_cal, test, alpha, "lac")


class APS(CalibratedMethod):
    """Adaptive prediction sets. A ``random_state`` randomizes the ranks."""

    name = "aps"

    def __init__(self, *, random_state=None):
        self.random_state = random_state

    def compute_sets(self, cal, y_cal, test, alpha):
        """Return split conformal sets with the APS score."""
        return conformal_sets(
            cal, y_cal, test, alpha, "aps", random_state=self.random_state
        )


class RAPS(CalibratedMethod):
    """Regularized APS: ``penalty`` for each rank after ``k_reg``."""

    name = "raps"

    def __init__(
        self, *, penalty=0.01, k_reg=1, penalty_offset=False, random_state=None
    ):
        self.penalty = penalty
        self.k_reg = k_reg
        self.penalty_offset = penalty_offset
        self.random_state = random_state

    def compute_sets(self, cal, y_cal, test, alpha):
        """Return split conformal sets with the RAPS score."""
        return conformal_sets(
            cal,
            y_cal,
            test,
            alpha,
            "raps",
            penalty=self.penalty,
            k_reg=self.k_reg,
            penalty_offset=self.penalty_offset,
            random_state=self.random_state,
        )


class SAPS(CalibratedMethod):
    """Sorted APS: the top probability plus ``weight`` for each further rank."""

    name = "saps"

    def __init__(self, *, weight=0.1, random_state=None):
        self.weight = weight
        self.random_state = random_state

    def compute_sets(self, cal, y_cal, test, alpha):
        """Return split conformal sets with the SAPS score."""
        return conformal_sets(
            cal,
            y_cal,
            test,
            alpha,
            "saps",
            weight=self.weight,
            random_state=self.random_state,
        )


class ClassConditional(CalibratedMethod):
    """One threshold per class (Mondrian calibration) with any split score."""

    name = "class_conditional"

    def __init__(self, *, score="lac", random_state=None):
        self.score = score
        self.random_state = random_state

    def compute_sets(self, cal, y_cal, test, alpha):
        """Return sets calibrated separately for each class."""
        return conformal_sets(
            cal,
            y_cal,
            test,
            alpha,
            self.score,
            groups=np.arange(cal.shape[1]),
            random_state=self.random_state,
        )


class Clustered(CalibratedMethod):
    """One LAC threshold per cluster of similar classes.

    Pass ``features`` to :meth:`fit` to group classes by their mean feature vector
    instead of their mean probabilities.
    """

    name = "clustered"

    def __init__(self, *, clusters=2, random_state=0):
        self.clusters = clusters
        self.random_state = random_state

    def fit(self, X, y, *, features=None):
        """Store calibration probabilities, labels and optional features."""
        super().fit(X, y)
        self.features_ = None if features is None else np.array(features)
        return self

    def compute_sets(self, cal, y_cal, test, alpha):
        """Return sets calibrated separately for each cluster of classes."""
        return clustered_sets(
            cal,
            y_cal,
            test,
            alpha,
            clusters=self.clusters,
            random_state=self.random_state,
            features=self.features_,
        )


class RC3P(CalibratedMethod):
    """Rank-calibrated class-conditional sets, as in the study notebook."""

    name = "rc3p"

    def __init__(self, *, truncated_gap=0.1):
        self.truncated_gap = truncated_gap

    def compute_sets(self, cal, y_cal, test, alpha):
        """Return labels that pass both the class threshold and the rank limit."""
        return rc3p_sets(cal, y_cal, test, alpha, truncated_gap=self.truncated_gap)


class MultiCP(CalibratedMethod):
    """Bonferroni intersection of the sets of several heads.

    ``score_params`` holds further arguments of :func:`clauq.conformal.scores`, for
    example ``{"penalty": 0.05, "k_reg": 5}`` with ``score="raps"``.
    """

    name = "multi_cp"
    input = "heads"

    def __init__(
        self,
        *,
        score="lac",
        score_params=None,
        decimals=None,
        holdout=0.0,
        holdout_seed=42,
        random_state=None,
    ):
        self.score = score
        self.score_params = score_params
        self.decimals = decimals
        self.holdout = holdout
        self.holdout_seed = holdout_seed
        self.random_state = random_state

    def compute_sets(self, cal, y_cal, test, alpha):
        """Return the intersection of the heads' sets."""
        return multi_cp(
            cal,
            y_cal,
            test,
            alpha,
            decimals=self.decimals,
            holdout=self.holdout,
            holdout_seed=self.holdout_seed,
            method=self.score,
            random_state=self.random_state,
            **(self.score_params or {}),
        )

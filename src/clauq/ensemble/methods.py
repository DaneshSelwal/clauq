"""Ensemble and draw-based methods, as classes that follow the rule.

They describe disagreement and need no calibration. ``fit`` only records the classes,
and ``alpha`` has no effect.
"""

import numpy as np
from sklearn.utils.validation import check_is_fitted

from .._base import UncertaintyMethod, UncertaintyResult, check_alpha
from .._validation import probabilities
from .credit import credit_uncertainty
from .entropy import ensemble_report
from .flip import flip_rate


class _DrawsMethod(UncertaintyMethod):
    def fit(self, X, y=None):
        """Record the classes. No labels are needed."""
        self.classes_ = np.arange(probabilities(X, 3).shape[-1])
        return self

    def _check(self, X):
        check_is_fitted(self, "classes_")
        p = probabilities(X, 3)
        if p.shape[-1] != len(self.classes_):
            raise ValueError(f"Expected {len(self.classes_)} class columns")
        return p

    def predict_proba(self, X):
        """Return the mean probabilities over the draws."""
        return self._check(X).mean(0)


class EnsembleUncertainty(_DrawsMethod):
    """Entropy decomposition, flip rate and credal sets of ensemble members (CreDE)."""

    name = "ensemble"
    input = "draws"

    def predict_result(self, X, alpha=0.1):
        """Return the ensemble report. The sets do not depend on alpha."""
        r = ensemble_report(self._check(X))
        return UncertaintyResult(
            method=self.name,
            alpha=check_alpha(alpha),
            prediction=self.classes_[r["mean"].argmax(-1)],
            probabilities=r["mean"],
            sets=r["sets"],
            uncertainty={
                k: r[k] for k in ("total", "aleatoric", "epistemic", "flip_rate")
            },
            bounds=(r["lower"], r["upper"]),
        )


class FlipRate(_DrawsMethod):
    """Share of stochastic draws that change the predicted class."""

    name = "flip_rate"
    input = "draws"
    gives_sets = False

    def __init__(self, *, threshold=0.05):
        self.threshold = threshold

    def predict(self, X):
        """Return the top label of the mean probabilities."""
        return self.classes_[flip_rate(self._check(X), self.threshold)["prediction"]]

    def predict_result(self, X, alpha=0.1):
        """Return the flip rate, the uncertain flag and the top-two gap."""
        p = self._check(X)
        r = flip_rate(p, self.threshold)
        return UncertaintyResult(
            method=self.name,
            alpha=check_alpha(alpha),
            prediction=self.classes_[r["prediction"]],
            probabilities=p.mean(0),
            uncertainty={k: r[k] for k in ("flip_rate", "uncertain", "gap")},
        )


class Credit(UncertaintyMethod):
    """Uncertainty and credal sets from the outputs of a CREDIT student."""

    name = "credit"
    input = "credit"

    def fit(self, X, y=None):
        """Record the classes. No labels are needed."""
        self.classes_ = np.arange(np.shape(X["p_star"])[-1])
        return self

    def predict_proba(self, X):
        """Return the student's class probabilities ``p_star``."""
        check_is_fitted(self, "classes_")
        p = np.asarray(X["p_star"])
        if p.ndim != 2 or p.shape[1] != len(self.classes_):
            raise ValueError(f"Expected p_star with {len(self.classes_)} class columns")
        return p

    def predict_result(self, X, alpha=0.1):
        """Return the CREDIT uncertainty. The sets do not depend on alpha."""
        p = self.predict_proba(X)
        r = credit_uncertainty(p, X["p_low"], X["delta_p"], X["au"])
        return UncertaintyResult(
            method=self.name,
            alpha=check_alpha(alpha),
            prediction=self.classes_[p.argmax(-1)],
            probabilities=p,
            sets=r["sets"],
            uncertainty={k: r[k] for k in ("total", "aleatoric", "epistemic")},
            bounds=(r["lower"], r["upper"]),
        )

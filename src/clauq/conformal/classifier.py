"""Split conformal prediction around a scikit-learn classifier."""

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted

from .._base import UncertaintyMethod, UncertaintyResult, check_alpha
from .._validation import indices
from ._scores import scores
from ._sets import prediction_sets


class SplitConformalClassifier(UncertaintyMethod):
    """Train a clone on a random proper training split, or use explicit calibration data."""

    name = "split_classifier"
    input = "features"

    def __init__(
        self,
        estimator,
        *,
        method="lac",
        calibration_size=0.25,
        random_state=None,
        class_conditional=False,
    ):
        self.estimator = estimator
        self.method = method
        self.calibration_size = calibration_size
        self.random_state = random_state
        self.class_conditional = class_conditional

    def fit(self, X, y, *, calibration=None):
        """Fit a clone of the estimator and keep the calibration scores."""
        if calibration is None:
            X, xc, y, yc = train_test_split(
                X, y, test_size=self.calibration_size, random_state=self.random_state
            )
        else:
            xc, yc = calibration
        model = clone(self.estimator).fit(X, y)
        labels = {c: i for i, c in enumerate(model.classes_)}
        try:
            idx = np.array([labels[c] for c in yc])
        except KeyError as e:
            raise ValueError("A calibration class is missing from training") from e
        a = scores(model.predict_proba(xc), self.method)
        self.y_cal_ = indices(idx, *a.shape)
        self.cal_scores_ = a
        self.classes_ = model.classes_
        self.estimator_ = model
        return self

    def predict_proba(self, X):
        """Return the class probabilities of the fitted estimator."""
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        """Return the labels predicted by the fitted estimator."""
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict(X)

    def predict_result(self, X, alpha=0.1):
        """Return labels, probabilities, sets and set sizes."""
        alpha = check_alpha(alpha)
        p = self.predict_proba(X)
        b = scores(p, self.method)
        groups = np.arange(len(self.classes_)) if self.class_conditional else None
        sets = prediction_sets(self.cal_scores_, self.y_cal_, b, alpha, groups)
        return UncertaintyResult(
            method=self.name,
            alpha=alpha,
            prediction=self.predict(X),
            probabilities=p,
            sets=sets,
            uncertainty={"set_size": sets.sum(-1)},
        )

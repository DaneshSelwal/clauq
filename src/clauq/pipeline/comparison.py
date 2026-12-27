"""Compare prediction sets on a common calibration and evaluation split."""

from .._base import get_method
from ..metrics import classification_report, set_report

DEFAULT_METHODS = ("lac", "aps", "raps", "saps", "class_conditional", "clustered")


def compare(cal, y_cal, test, y_test, alpha=0.1, *, methods=DEFAULT_METHODS, bins=15):
    """Evaluate methods with shared held-out labels and no test-time tuning.

    methods holds registered names that work on class probabilities. The default is the
    six split conformal methods of :data:`DEFAULT_METHODS`, each with default settings.
    """
    baseline = classification_report(y_test, test, bins)
    masks = {
        m: get_method(m).fit(cal, y_cal).predict_set(test, alpha) for m in methods
    }
    return {
        "classification": baseline,
        "methods": {m: set_report(y_test, s, alpha=alpha) for m, s in masks.items()},
    }

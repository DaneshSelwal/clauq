"""Accuracy and calibration of class probabilities."""

import numpy as np

from .._validation import indices, probabilities


def classification_report(y, p, bins=15):
    """Top-label calibration error, accuracy, multiclass Brier score and log loss."""
    p = probabilities(p)
    y = indices(y, *p.shape)
    if not isinstance(bins, int) or bins < 1:
        raise ValueError("bins must be positive")
    correct = p.argmax(1) == y
    conf = p.max(1)
    ids = np.minimum((bins * conf).astype(int), bins - 1)
    ece = np.abs(np.bincount(ids, weights=correct - conf)).sum() / len(y)
    true = p[np.arange(len(y)), y]
    return {
        "accuracy": float(correct.mean()),
        "ece": float(ece),
        "brier": float(np.mean((p * p).sum(1) - 2 * true + 1)),
        "nll": float(-np.log(np.maximum(true, 1e-15)).mean()),
    }

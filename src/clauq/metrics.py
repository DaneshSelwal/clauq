"""Classification reliability and prediction set summaries."""

import numpy as np

from .conformal import indices, probabilities


def set_report(y, sets, *, classes=None, alpha=0.1):
    """Report empirical coverage and efficiency. Pass classes for non-index labels."""
    s = np.asarray(sets)
    if s.ndim != 2 or min(s.shape) == 0 or s.dtype.kind != "b" or not 0 < alpha < 1:
        raise ValueError("Expected boolean masks and 0 < alpha < 1")
    if classes is not None:
        lookup = {v: i for i, v in enumerate(classes)}
        if len(lookup) != s.shape[1] or len(classes) != len(lookup):
            raise ValueError("Invalid class order")
        try:
            y = [lookup[v] for v in y]
        except KeyError as e:
            raise ValueError("Unknown class") from e
    y = indices(y, *s.shape)
    hit = s[np.arange(len(s)), y]
    size = s.sum(axis=1)
    return {
        "coverage": float(hit.mean()),
        "target": 1 - alpha,
        "mean_size": float(size.mean()),
        "empty_rate": float((size == 0).mean()),
        "singleton_rate": float((size == 1).mean()),
        "class_coverage": [
            float(hit[y == c].mean()) if (y == c).any() else None
            for c in range(s.shape[1])
        ],
    }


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

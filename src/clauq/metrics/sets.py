"""Prediction set summaries."""

import numpy as np

from .._validation import indices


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

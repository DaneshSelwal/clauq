"""Finite-sample split threshold."""

import numpy as np


def quantile(scores, alpha):
    """Finite-sample split threshold, including the infinite order statistic."""
    s = np.asarray(scores, float)
    if s.ndim != 1 or not np.isfinite(s).all() or not 0 < alpha < 1:
        raise ValueError("Expected finite scores and 0 < alpha < 1")
    rank = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return np.inf if rank > len(s) else np.partition(s, rank - 1)[rank - 1]

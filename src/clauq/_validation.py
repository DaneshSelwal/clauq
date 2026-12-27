"""Input checks shared by every subpackage."""

import numpy as np


def probabilities(p, ndim=2):
    p = np.asarray(p, dtype=float)
    if (
        p.ndim != ndim
        or min(p.shape) < 1
        or p.shape[-1] < 2
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(-1), 1, atol=1e-6)
    ):
        raise ValueError(
            "Expected nonnegative, finite probabilities summing to one on the last axis"
        )
    return p


def indices(y, n, k):
    y = np.asarray(y)
    if y.shape != (n,) or y.dtype.kind not in "iu" or np.any((y < 0) | (y >= k)):
        raise ValueError("Use one zero-based integer class index per sample")
    return y

"""Credal sets by interval dominance."""

import numpy as np


def credal_sets(lower, upper, *, check=True):
    """Retain every label whose upper bound reaches the largest lower bound.

    With check=False the bounds need not form a feasible credal set (as with
    CREDIT's learned bounds); upper is first raised to at least lower.
    """
    lo, hi = np.asarray(lower, float), np.asarray(upper, float)
    if not check:
        if lo.ndim != 2 or lo.shape != hi.shape or not np.isfinite([lo, hi]).all():
            raise ValueError("Expected finite bound matrices of equal shape")
        return np.maximum(hi, lo) >= lo.max(1, keepdims=True)
    if (
        lo.ndim != 2
        or lo.shape != hi.shape
        or min(lo.shape) < 1
        or not np.all((0 <= lo) & (lo <= hi) & (hi <= 1))
        or (lo.sum(1) > 1 + 1e-6).any()
        or (hi.sum(1) < 1 - 1e-6).any()
    ):
        raise ValueError("Infeasible probability bounds")
    return hi >= lo.max(1, keepdims=True)

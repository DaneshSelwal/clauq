"""Rank-calibrated class-conditional sets (RC3P), as in the study notebook."""

import numpy as np

from .._validation import indices, probabilities
from ._quantile import quantile


def rc3p_sets(cal, y, test, alpha=0.05, *, truncated_gap=0.1):
    """Reproduce the study's RC3P rank search using calibration examples only.

    Rank limits and LAC thresholds share calibration data. Treat coverage as
    empirical. A class absent from calibration is always admitted.
    """
    a, b = probabilities(cal), probabilities(test)
    y = indices(y, *a.shape)
    n, k = a.shape
    if (
        k != b.shape[1]
        or not 0 < alpha < 1
        or not np.isfinite(truncated_gap)
        or truncated_gap < 0
    ):
        raise ValueError("Check class columns, alpha and truncated_gap")

    def ranks(p):
        return np.argsort(np.argsort(-p, axis=1), axis=1) + 1

    r = ranks(a)
    levels = np.arange(1, k + 1)
    adjusted = alpha - truncated_gap / np.sqrt(n / k)
    errors = np.ones((k, k))
    for c in range(k):
        observed = r[y == c, c]
        if observed.size:
            errors[c] = 1 - (observed[:, None] <= levels).mean(0)
    eligible = errors < adjusted
    minimum = np.where(eligible.any(1), eligible.argmax(1) + 1, k)
    best = np.inf
    for mix in np.linspace(0, 1, k - int(minimum.max()) + 1):
        limits = np.ceil((1 - mix) * minimum + mix * k).astype(int)
        cutoffs = np.zeros(k)
        for c, limit in enumerate(limits):
            subset = a[(y == c) & (r[:, c] <= limit), c]
            budget = adjusted - errors[c, limit - 1]
            if subset.size and budget > 0:
                cutoffs[c] = 1 - quantile(1 - subset, budget)
        size = np.count_nonzero((a >= cutoffs) & (r <= limits))
        if size < best:
            best = size
            chosen = limits, cutoffs
    limits, cutoffs = chosen
    return (b >= cutoffs) & (ranks(b) <= limits)

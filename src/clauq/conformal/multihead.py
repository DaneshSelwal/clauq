"""Multi-CP: one calibrated set per head, intersected with a Bonferroni correction."""

import numpy as np

from .._validation import indices, probabilities
from ._scores import scores
from ._sets import conformal_sets, prediction_sets


def multi_cp(
    cal, y, test, alpha=0.1, *, decimals=None, holdout=0.0, holdout_seed=42, **kwargs
):
    """Bonferroni intersection with arrays shaped (heads, samples, classes).

    Each head is calibrated at alpha / heads and the sets are intersected, so the joint
    set covers with probability at least 1 - alpha. decimals rounds scores and holdout
    drops a seeded fraction of calibration points first; the study's stage 07 and 11
    protocol uses decimals=4 and holdout=0.05.
    """
    a, b = probabilities(cal, 3), probabilities(test, 3)
    if len(a) != len(b) or not 0 < alpha < 1 or not 0 <= holdout < 1:
        raise ValueError("Check head counts, alpha and holdout")
    y = indices(y, a.shape[1], a.shape[2])
    if holdout:
        n = a.shape[1]
        drop = np.random.default_rng(holdout_seed).choice(
            n, max(1, int(n * holdout)), replace=False
        )
        keep = np.ones(n, bool)
        keep[drop] = False
        a, y = a[:, keep], y[keep]
    if decimals is None:
        return np.logical_and.reduce(
            [conformal_sets(x, y, z, alpha / len(a), **kwargs) for x, z in zip(a, b)]
        )
    method = kwargs.pop("method", "lac")
    seed = kwargs.pop("random_state", None)
    rng = None if seed is None else np.random.default_rng(seed)
    out = []
    for x, z in zip(a, b):
        sa = np.round(scores(x, method, rng=rng, **kwargs), decimals)
        sb = np.round(scores(z, method, rng=rng, **kwargs), decimals)
        out.append(prediction_sets(sa, y, sb, alpha / len(a)))
    return np.logical_and.reduce(out)

"""Prediction sets from scores or probabilities."""

import numpy as np

from .._validation import indices
from ._quantile import quantile
from ._scores import scores
from .rc3p import rc3p_sets


def prediction_sets(cal_scores, y, test_scores, alpha=0.1, groups=None):
    """Calibrate precomputed scores. Optional groups assign each class to a stratum."""
    a, b = (np.asarray(x, float) for x in (cal_scores, test_scores))
    if (
        a.ndim != 2
        or b.ndim != 2
        or a.shape[1] != b.shape[1]
        or min(a.shape) < 1
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Expected finite score matrices with matching class columns")
    y = indices(y, *a.shape)
    true = a[np.arange(len(y)), y]
    if groups is None:
        return b <= quantile(true, alpha)
    g = np.asarray(groups)
    if g.shape != (a.shape[1],) or g.dtype.kind not in "iu":
        raise ValueError("Provide an integer group for each class")
    thresholds = {v: quantile(true[g[y] == v], alpha) for v in np.unique(g)}
    return b <= np.array([thresholds[v] for v in g])


def conformal_sets(
    cal, y, test, alpha=0.1, method="lac", *, groups=None, random_state=None, **kwargs
):
    """Compute masks from probabilities. A seed enables randomized scores."""
    if method == "rc3p":
        if groups is not None or random_state is not None:
            raise ValueError(
                "RC3P uses built-in class thresholds and deterministic ranks"
            )
        return rc3p_sets(cal, y, test, alpha, **kwargs)
    rng = None if random_state is None else np.random.default_rng(random_state)
    a, b = (scores(p, method, rng=rng, **kwargs) for p in (cal, test))
    return prediction_sets(a, y, b, alpha, groups)

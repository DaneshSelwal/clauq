"""Conformal prediction for probability matrices and sklearn estimators."""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted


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


def quantile(scores, alpha):
    """Finite-sample split threshold, including the infinite order statistic."""
    s = np.asarray(scores, float)
    if s.ndim != 1 or not np.isfinite(s).all() or not 0 < alpha < 1:
        raise ValueError("Expected finite scores and 0 < alpha < 1")
    rank = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return np.inf if rank > len(s) else np.partition(s, rank - 1)[rank - 1]


def scores(
    p,
    method="lac",
    *,
    penalty=0.01,
    k_reg=1,
    weight=0.1,
    rng=None,
    penalty_offset=False,
):
    """Candidate-label scores. Pass a NumPy Generator for randomized ranks.

    With penalty_offset, randomized RAPS also scales the current rank's penalty by
    the random offset, as the Multi-CP reference code does (scores of p + penalty).
    """
    p = probabilities(p)
    if method == "lac":
        return 1 - p
    if method not in ("aps", "raps", "saps"):
        raise ValueError("Choose lac, aps, raps or saps")
    if not (
        np.isfinite([penalty, weight]).all()
        and penalty >= 0
        and weight > 0
        and isinstance(k_reg, int)
        and k_reg >= 0
    ):
        raise ValueError("Invalid rank score parameters")
    order = np.argsort(-p, axis=1, kind="stable")
    sorted_p = np.take_along_axis(p, order, axis=1)
    rank = np.arange(1, p.shape[1] + 1)
    u = 1 if rng is None else rng.random((len(p), 1))
    result = np.cumsum(sorted_p, axis=1) - (1 - u) * sorted_p
    if method == "raps":
        result += penalty * np.maximum(rank - k_reg, 0)
        if penalty_offset:
            result -= (1 - u) * penalty * (rank > k_reg)
    if method == "saps":
        top = sorted_p[:, :1]
        result = np.where(rank == 1, u * top, top + weight * (rank - 2 + u))
    return np.take_along_axis(result, np.argsort(order, axis=1), axis=1)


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


class SplitConformalClassifier(ClassifierMixin, BaseEstimator):
    """Train a clone on a random proper training split, or use explicit calibration data."""

    def __init__(
        self,
        estimator,
        *,
        method="lac",
        calibration_size=0.25,
        random_state=None,
        class_conditional=False,
    ):
        self.estimator = estimator
        self.method = method
        self.calibration_size = calibration_size
        self.random_state = random_state
        self.class_conditional = class_conditional

    def fit(self, X, y, *, calibration=None):
        if calibration is None:
            X, xc, y, yc = train_test_split(
                X, y, test_size=self.calibration_size, random_state=self.random_state
            )
        else:
            xc, yc = calibration
        model = clone(self.estimator).fit(X, y)
        labels = {c: i for i, c in enumerate(model.classes_)}
        try:
            idx = np.array([labels[c] for c in yc])
        except KeyError as e:
            raise ValueError("A calibration class is missing from training") from e
        a = scores(model.predict_proba(xc), self.method)
        self.y_cal_ = indices(idx, *a.shape)
        self.cal_scores_ = a
        self.classes_ = model.classes_
        self.estimator_ = model
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict(X)

    def predict_set(self, X, alpha=0.1):
        b = scores(self.predict_proba(X), self.method)
        groups = np.arange(len(self.classes_)) if self.class_conditional else None
        return prediction_sets(self.cal_scores_, self.y_cal_, b, alpha, groups)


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

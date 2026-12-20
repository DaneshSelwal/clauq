"""Compare prediction sets on a common calibration and evaluation split."""

import numpy as np
from sklearn.cluster import KMeans

from .conformal import conformal_sets, indices, probabilities
from .metrics import classification_report, set_report


def clustered_sets(
    cal, y, test, alpha=0.1, *, clusters=2, random_state=0, features=None
):
    """Group classes on one half of the calibration data and calibrate LAC on the other.

    Classes are clustered by their mean calibration probability vector or, when given,
    by their mean row of ``features`` (one row per calibration sample, for example a
    model's latent embedding). A class absent from the grouping half takes the overall
    mean. The first ``n // 2`` points of a seeded permutation form the grouping half,
    as in the study's stage 01 and 10 notebooks (Ding et al., 2023).
    """
    a = probabilities(cal)
    y = indices(y, *a.shape)
    if len(a) < 2:
        raise ValueError("Need separate grouping and calibration observations")
    k = a.shape[1]
    if not isinstance(clusters, int) or not 1 <= clusters <= k:
        raise ValueError("clusters must be an integer between 1 and the class count")
    order = np.random.default_rng(random_state).permutation(len(a))
    fit, hold = order[: len(a) // 2], order[len(a) // 2 :]
    if features is None:
        profiles = np.zeros((k, k))
        np.add.at(profiles, y[fit], a[fit])
        profiles /= np.maximum(1, np.bincount(y[fit], minlength=k))[:, None]
    else:
        f = np.asarray(features)
        if f.dtype.kind != "f":
            f = f.astype(float)
        if f.ndim != 2 or len(f) != len(a) or not np.isfinite(f).all():
            raise ValueError("Provide one finite feature row per calibration sample")
        overall = f[fit].mean(0)
        profiles = np.array(
            [
                f[fit][y[fit] == c].mean(0) if (y[fit] == c).any() else overall
                for c in range(k)
            ]
        )
    groups = KMeans(
        n_clusters=clusters, n_init=10, random_state=random_state
    ).fit_predict(profiles)
    return conformal_sets(a[hold], y[hold], test, alpha, groups=groups)


def compare(cal, y_cal, test, y_test, alpha=0.1):
    """Evaluate six methods with shared held-out labels and no test-time tuning."""
    baseline = classification_report(y_test, test)
    masks = {
        m: conformal_sets(cal, y_cal, test, alpha, m)
        for m in ("lac", "aps", "raps", "saps")
    }
    masks["class_conditional"] = conformal_sets(
        cal, y_cal, test, alpha, groups=np.arange(np.shape(cal)[1])
    )
    masks["clustered"] = clustered_sets(cal, y_cal, test, alpha)
    return {
        "classification": baseline,
        "methods": {m: set_report(y_test, s, alpha=alpha) for m, s in masks.items()},
    }

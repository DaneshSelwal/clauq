"""Compare prediction sets on a common calibration and evaluation split."""

import numpy as np
from sklearn.cluster import KMeans

from .conformal import conformal_sets, indices, probabilities
from .metrics import classification_report, set_report


def clustered_sets(cal, y, test, alpha=0.1, *, clusters=2, random_state=0):
    """Use disjoint halves to learn class profiles and calibrate grouped LAC."""
    a = probabilities(cal)
    y = indices(y, *a.shape)
    if len(a) < 2:
        raise ValueError("Need separate grouping and calibration observations")
    fit, hold = np.array_split(
        np.random.default_rng(random_state).permutation(len(a)), 2
    )
    profiles = np.zeros((a.shape[1], a.shape[1]))
    np.add.at(profiles, y[fit], a[fit])
    profiles /= np.maximum(1, np.bincount(y[fit], minlength=a.shape[1]))[:, None]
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

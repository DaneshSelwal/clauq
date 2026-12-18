"""Monte-Carlo checks of the coverage guarantees stated in the documentation.

Each test draws exchangeable calibration and evaluation data many times and compares the
average coverage with the finite-sample bounds. Labels are drawn from the probabilities, so
the classifier is calibrated, but the bounds hold for any fixed classifier. Tolerances are four
Monte-Carlo standard errors, so a correct method fails with probability below about 1e-4.
"""

import numpy as np
import pytest
from sklearn.naive_bayes import GaussianNB

from clauq.benchmark import clustered_sets
from clauq.conformal import SplitConformalClassifier, conformal_sets, multi_cp

pytestmark = pytest.mark.statistical

ALPHA = 0.1
CLASSES = 5


def draw(rng, n, concentration=0.5):
    p = rng.dirichlet(np.full(CLASSES, concentration), size=n)
    y = (p.cumsum(1) > rng.random((n, 1))).argmax(1)
    return p, y


def coverages(trials, n_cal, n_test, make_sets, seed):
    rng = np.random.default_rng(seed)
    out = np.empty(trials)
    for t in range(trials):
        cal, y_cal = draw(rng, n_cal)
        test, y_test = draw(rng, n_test)
        sets = make_sets(cal, y_cal, test, t)
        out[t] = sets[np.arange(n_test), y_test].mean()
    return out


def bounds(cov, n_cal, upper=True):
    tol = 4 * cov.std(ddof=1) / np.sqrt(len(cov))
    mean = cov.mean()
    assert mean >= 1 - ALPHA - tol, (mean, tol)
    if upper:
        assert mean <= 1 - ALPHA + 1 / (n_cal + 1) + tol, (mean, tol)


@pytest.mark.parametrize("method", ["lac", "aps", "raps", "saps"])
def test_split_coverage_is_bounded_on_both_sides(method):
    n_cal = 200
    cov = coverages(
        300, n_cal, 400, lambda a, y, b, t: conformal_sets(a, y, b, ALPHA, method), 1
    )
    bounds(cov, n_cal)


@pytest.mark.parametrize("method", ["aps", "raps", "saps"])
def test_randomized_rank_scores_keep_coverage(method):
    n_cal = 150

    def sets(a, y, b, t):
        return conformal_sets(a, y, b, ALPHA, method, random_state=t)

    bounds(coverages(300, n_cal, 300, sets, 2), n_cal)


def test_small_calibration_sample_still_covers():
    # n = 20, alpha = 0.1: rank ceil(21 * 0.9) = 19, so E[coverage] = 19/21. Dropping the +1
    # gives rank 18 and 18/21 < 0.9, which this test must catch.
    n_cal = 20
    cov = coverages(
        3000, n_cal, 50, lambda a, y, b, t: conformal_sets(a, y, b, ALPHA), 3
    )
    bounds(cov, n_cal)


def test_too_small_calibration_returns_all_labels():
    rng = np.random.default_rng(4)
    a, y = draw(rng, 8)
    b, _ = draw(rng, 10)
    assert conformal_sets(a, y, b, ALPHA).all()


def test_class_conditional_covers_every_class():
    rng = np.random.default_rng(5)
    groups = np.arange(CLASSES)
    hits = [[] for _ in range(CLASSES)]
    for _ in range(300):
        cal, y_cal = draw(rng, 300)
        test, y_test = draw(rng, 300)
        sets = conformal_sets(cal, y_cal, test, ALPHA, groups=groups)
        hit = sets[np.arange(len(y_test)), y_test]
        for c in range(CLASSES):
            if (y_test == c).any():
                hits[c].append(hit[y_test == c].mean())
    for c in range(CLASSES):
        bounds(np.array(hits[c]), 0, upper=False)


def test_multi_cp_keeps_the_bonferroni_lower_bound():
    heads = 3
    rng = np.random.default_rng(6)
    cov = np.empty(200)
    for t in range(len(cov)):
        cal, y_cal = draw(rng, 200)
        test, y_test = draw(rng, 300)

        def noisy(p):
            z = np.log(p) + rng.normal(0, 0.5, (heads, *p.shape))
            e = np.exp(z - z.max(-1, keepdims=True))
            return e / e.sum(-1, keepdims=True)

        sets = multi_cp(noisy(cal), y_cal, noisy(test), ALPHA)
        cov[t] = sets[np.arange(len(y_test)), y_test].mean()
    bounds(cov, 200, upper=False)


def test_clustered_calibration_keeps_marginal_coverage():
    def sets(a, y, b, t):
        return clustered_sets(a, y, b, ALPHA, clusters=2, random_state=t)

    bounds(coverages(150, 400, 300, sets, 7), 200, upper=False)


def test_split_classifier_covers_with_a_fitted_model():
    rng = np.random.default_rng(8)
    centres = rng.normal(0, 1.5, (CLASSES, 4))

    def sample(n):
        y = rng.integers(0, CLASSES, n)
        return centres[y] + rng.normal(size=(n, 4)), y

    cov = np.empty(150)
    for t in range(len(cov)):
        X, y = sample(400)
        X_test, y_test = sample(300)
        model = SplitConformalClassifier(
            GaussianNB(), calibration_size=0.5, random_state=t
        )
        mask = model.fit(X, y).predict_set(X_test, alpha=ALPHA)
        cov[t] = mask[np.arange(len(y_test)), y_test].mean()
    bounds(cov, 200)

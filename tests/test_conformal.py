"""Scores, thresholds, prediction sets and the scikit-learn wrapper."""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from clauq.conformal import (
    SplitConformalClassifier,
    clustered_sets,
    conformal_sets,
    multi_cp,
    quantile,
    rc3p_sets,
    scores,
)
from clauq.metrics import set_report


def test_quantile():
    assert np.isinf(quantile([0.2, 0.4], 0.1))
    assert quantile([0.2, 0.1, 0.4], 0.5) == 0.2
    assert np.isinf(quantile([], 0.2))
    with pytest.raises(ValueError):
        quantile([1], 0)


@pytest.mark.parametrize(
    "method,expected",
    [
        ("lac", [0.7, 0.4, 0.9]),
        ("aps", [0.9, 0.6, 1]),
        ("raps", [0.91, 0.6, 1.02]),
        ("saps", [0.7, 0.6, 0.8]),
    ],
)
def test_order(method, expected):
    np.testing.assert_allclose(scores([[0.3, 0.6, 0.1]], method)[0], expected)


@pytest.mark.parametrize("p", [[[0.3, 0.3]], [[1.1, -0.1]], [[np.nan, 0]], []])
def test_invalid(p):
    with pytest.raises(ValueError):
        scores(p)


@pytest.mark.parametrize("method", ["lac", "aps", "raps", "saps"])
def test_exchangeable_coverage(method):
    rng = np.random.default_rng(7)
    rates = []
    for _ in range(150):
        p = rng.dirichlet(np.ones(4), 400)
        y = (rng.random((400, 1)) > p.cumsum(1)).sum(1)
        sets = conformal_sets(
            p[:199], y[:199], p[199:], method=method, random_state=rng
        )
        rates.append(sets[np.arange(201), y[199:]].mean())
    assert 0.88 < np.mean(rates) < 0.92


def test_missing_class_and_intersection():
    p = np.tile([0.99, 0.01], (40, 1))
    y = np.zeros(40, int)
    assert conformal_sets(p, y, p, groups=[0, 1]).all()
    a = np.stack([p, p])
    b = np.stack([p, p[:, ::-1]])
    assert not multi_cp(a, y, b).any()


def test_estimator():
    X = np.arange(60).reshape(-1, 1)
    y = np.where(X.ravel() > 30, "rice", "wheat")
    model = LogisticRegression()
    cp = SplitConformalClassifier(model, random_state=9).fit(X, y)
    assert not hasattr(model, "classes_")
    assert cp.predict_set(X).shape == (60, 2)
    assert set_report(y, cp.predict_set(X), classes=cp.classes_)["coverage"] > 0.8
    cp.fit(X, y, calibration=(X, y))
    assert len(cp.y_cal_) == 60


def test_rc3p_only_uses_calibration():
    a = np.tile([[0.8, 0.2], [0.2, 0.8]], (150, 1))
    y = a.argmax(1)
    x = np.array([[0.81, 0.19], [0.5, 0.5], [0.1, 0.9]])
    mask = rc3p_sets(a, y, x)
    np.testing.assert_array_equal(mask, [[1, 0], [0, 0], [0, 1]])
    assert rc3p_sets(a[:2], [0, 0], x)[:, 1].all()
    np.testing.assert_array_equal(mask[:1], conformal_sets(a, y, x[:1], 0.05, "rc3p"))


def test_clustered_sets_with_features_groups_by_embedding():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(4), 50)
    p = rng.dirichlet(np.ones(4), len(y))
    # Classes 0,1 and 2,3 share an embedding cluster.
    emb = np.where(y[:, None] < 2, 0.0, 10.0) + rng.normal(0, 0.1, (len(y), 3))
    test = rng.dirichlet(np.ones(4), 30)
    a = clustered_sets(p, y, test, 0.1, clusters=2, features=emb)
    # Same thresholds as Mondrian calibration on the grouping {0,1} / {2,3}
    order = np.random.default_rng(0).permutation(len(y))
    hold = order[len(y) // 2 :]

    for groups in ([0, 0, 1, 1], [1, 1, 0, 0]):
        b = conformal_sets(p[hold], y[hold], test, 0.1, groups=np.array(groups))
        if (a == b).all():
            break
    else:
        raise AssertionError("Feature clusters were not used")
    with pytest.raises(ValueError):
        clustered_sets(p, y, test, features=emb[:-1])


def test_multicp_raps_scores_match_the_reference_formula():
    rng = np.random.default_rng(2)
    p = rng.dirichlet(np.ones(6), 50)
    u = np.random.default_rng(7).random((50, 1))
    got = scores(
        p,
        "raps",
        penalty=0.05,
        k_reg=5,
        rng=np.random.default_rng(7),
        penalty_offset=True,
    )
    order = np.argsort(-p, axis=1, kind="stable")
    srt = np.take_along_axis(p, order, 1) + np.array([0] * 5 + [0.05])
    ref = srt.cumsum(1) - (1 - u) * srt
    np.testing.assert_allclose(got, np.take_along_axis(ref, np.argsort(order, 1), 1))


def test_multi_cp_study_protocol_keeps_coverage():
    rng = np.random.default_rng(4)
    heads, n, k = 3, 600, 5
    base = rng.dirichlet(np.ones(k) * 0.7, 2 * n)
    y = np.array([rng.choice(k, p=q) for q in base])
    draws = np.stack(
        [0.8 * base + 0.2 * rng.dirichlet(np.ones(k), 2 * n) for _ in range(heads)]
    )
    sets = multi_cp(
        draws[:, :n],
        y[:n],
        draws[:, n:],
        0.1,
        decimals=4,
        holdout=0.05,
        method="saps",
        weight=0.3,
        random_state=0,
    )
    assert sets.shape == (n, k)
    assert sets[np.arange(n), y[n:]].mean() >= 0.85

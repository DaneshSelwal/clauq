import json
import sys

import numpy as np
import pytest
from scipy.ndimage import maximum_filter
from sklearn.linear_model import LogisticRegression

from clauq.conformal import (
    SplitConformalClassifier,
    conformal_sets,
    multi_cp,
    quantile,
    scores,
)
from clauq.ensemble import credal_sets, ensemble_report
from clauq.metrics import classification_report, set_report
from clauq.pipeline import main
from clauq.spatial import spatial_scores, spatial_split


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


def test_scene():
    m = spatial_split(np.ones((100, 100), int))
    assert np.max(sum(m.values())) == 1
    assert not np.any(
        maximum_filter(m["calibration"] | m["evaluation"], size=9)
        & (m["train"] | m["validation"])
    )
    p = np.array([[[0.8, 0.2], [0.4, 0.6]]])
    np.testing.assert_allclose(
        spatial_scores(p, strength=1, method="lac"), 1 - p[:, ::-1]
    )


def test_draws():
    d = ensemble_report([[[1, 0]], [[0, 1]]])
    assert d["total"][0] == d["epistemic"][0] == 1
    assert d["aleatoric"][0] == 0 and d["flip_rate"][0] == 0.5 and d["sets"].all()
    with pytest.raises(ValueError):
        credal_sets([[0.8, 0.8]], [[1, 1]])
    assert classification_report([1], [[0, 1]])["ece"] == 0


@pytest.mark.parametrize("p", [[[0.3, 0.3]], [[1.1, -0.1]], [[np.nan, 0]], []])
def test_invalid(p):
    with pytest.raises(ValueError):
        scores(p)


def test_cli(tmp_path, monkeypatch, capsys):
    p = np.tile([[0.9, 0.1], [0.2, 0.8]], (30, 1))
    path = tmp_path / "data.npz"
    np.savez(path, cal=p, y_cal=p.argmax(1), test=p, y_test=p.argmax(1))
    monkeypatch.setattr(sys, "argv", ["clauq-run", str(path), "--method", "all"])
    main()
    assert len(json.loads(capsys.readouterr().out)["methods"]) == 6


def test_version_is_exposed():
    import clauq
    from clauq._version import __version__

    assert clauq.__version__ == __version__
    assert __version__.count(".") == 2

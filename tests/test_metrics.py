"""Prediction set and probability metrics."""

import numpy as np
import pytest

from clauq.metrics import classification_report, set_report


def test_set_report_counts_by_hand():
    sets = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 0], [0, 1, 0]], bool)
    r = set_report([0, 0, 1, 0], sets, alpha=0.2)
    assert r["coverage"] == 0.5 and r["target"] == 0.8
    assert r["mean_size"] == 1 and r["empty_rate"] == 0.25
    assert r["singleton_rate"] == 0.5
    assert r["class_coverage"] == [2 / 3, 0, None]
    named = set_report(list("aaba"), sets, classes=list("abc"), alpha=0.2)
    assert named == r
    with pytest.raises(ValueError, match="Unknown class"):
        set_report(list("aabz"), sets, classes=list("abc"))
    with pytest.raises(ValueError):
        set_report([0, 0, 1, 0], sets.astype(int))


def test_classification_report_by_hand():
    r = classification_report([0, 1], [[0.8, 0.2], [0.6, 0.4]])
    assert r["accuracy"] == 0.5
    np.testing.assert_allclose(r["brier"], (0.08 + 0.72) / 2)
    np.testing.assert_allclose(r["nll"], -(np.log(0.8) + np.log(0.4)) / 2)
    np.testing.assert_allclose(r["ece"], (0.2 + 0.6) / 2)
    with pytest.raises(ValueError):
        classification_report([0], [[0.5, 0.5]], bins=0)

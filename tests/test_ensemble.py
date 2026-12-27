"""Entropy decomposition, credal sets, flip rate and CREDIT."""

import numpy as np
import pytest

from clauq.ensemble import (
    credal_sets,
    credit_targets,
    credit_uncertainty,
    ensemble_report,
    flip_rate,
)
from clauq.metrics import classification_report


def test_draws():
    d = ensemble_report([[[1, 0]], [[0, 1]]])
    assert d["total"][0] == d["epistemic"][0] == 1
    assert d["aleatoric"][0] == 0 and d["flip_rate"][0] == 0.5 and d["sets"].all()
    with pytest.raises(ValueError):
        credal_sets([[0.8, 0.8]], [[1, 1]])
    assert classification_report([1], [[0, 1]])["ece"] == 0


def test_flip_rate_counts_draws_that_change_the_top_label():
    draws = np.array(
        [
            [[0.7, 0.3], [0.5, 0.5]],
            [[0.6, 0.4], [0.2, 0.8]],
            [[0.4, 0.6], [0.3, 0.7]],
            [[0.8, 0.2], [0.1, 0.9]],
        ]
    )
    f = flip_rate(draws, threshold=0.2)
    np.testing.assert_array_equal(f["prediction"], [0, 1])
    np.testing.assert_allclose(f["flip_rate"], [0.25, 0.25])
    np.testing.assert_array_equal(f["uncertain"], [True, True])
    np.testing.assert_allclose(f["gap"], [0.25, 0.45])
    assert not flip_rate(draws, threshold=0.25)["uncertain"].any()
    with pytest.raises(ValueError):
        flip_rate(draws[0])


def test_credit_targets_and_uncertainty():
    rng = np.random.default_rng(3)
    draws = rng.dirichlet(np.ones(4), (5, 20))
    t = credit_targets(draws)
    np.testing.assert_allclose(t["p_star"], draws.mean(0))
    np.testing.assert_allclose(t["p_low"] + t["delta_p"], draws.max(0))
    report = ensemble_report(draws)
    np.testing.assert_allclose(t["au"][:, 0], report["aleatoric"], atol=1e-9)
    u = credit_uncertainty(t["p_star"], t["p_low"], t["delta_p"], t["au"])
    np.testing.assert_allclose(u["total"], report["total"], atol=1e-9)
    np.testing.assert_allclose(u["epistemic"], report["epistemic"], atol=1e-9)
    np.testing.assert_array_equal(u["sets"], report["sets"])
    # Learned bounds need not be feasible; unchecked sets still keep the top lower bound.
    lo = np.array([[0.6, 0.5, 0.1]])
    hi = np.array([[0.55, 0.9, 0.2]])
    np.testing.assert_array_equal(
        credit_uncertainty(lo, lo, hi - lo, [0.1])["sets"], [[True, True, False]]
    )

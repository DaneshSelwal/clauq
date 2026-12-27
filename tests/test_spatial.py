"""Spatial split, smoothing and scene prediction."""

import numpy as np
import pytest
from scipy.ndimage import maximum_filter

from clauq.spatial import (
    evaluate_scene,
    predict_scene,
    sacp_scores,
    smooth_probabilities,
    spatial_scores,
    spatial_split,
)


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


def test_nearest_edge_randomized_aps():
    p = np.tile([0.8, 0.2], (3, 4, 1))
    u = np.random.default_rng(42).random((3, 4))
    raw = np.stack([0.8 * u, 0.8 + 0.2 * u], axis=-1)
    padded = np.pad(raw, ((1, 1), (1, 1), (0, 0)), mode="edge")
    expected = 0.5 * raw[0, 0] + 0.5 * (padded[:3, :3].sum((0, 1)) - raw[0, 0]) / 8
    np.testing.assert_allclose(sacp_scores(p)[0, 0], expected)
    y = np.ones((3, 4), int)
    c = np.indices(y.shape)[0] == 0
    maps, rep = evaluate_scene(
        p, y, c, ~c, method="sacp", class_conditional=True, alpha=0.4
    )
    assert maps["sets"][:, :, 1].all()
    assert rep["prediction_sets"]["class_coverage"][1] is None


def test_custom_patch_batches():
    image = np.arange(20).reshape(4, 5, 1) / 20

    def predict(b):
        x = b[:, 1, 1, 0]
        return np.stack((x, 1 - x), axis=1)

    p = predict_scene(predict, image, patch_size=3, batch_size=7)
    np.testing.assert_allclose(p[:, :, 0], image[:, :, 0])
    with pytest.raises(ValueError):
        predict_scene(lambda b: [[0.2, 0.8]], image)


def test_flattened_estimator_matches_callable():
    class PatchClassifier:
        def predict_proba(self, x):
            assert x.shape[1] == 18
            return x[:, 8:10]

    x = np.linspace(0, 1, 30).reshape(5, 6)
    image = np.stack([x, 1 - x], axis=-1)
    flat = predict_scene(PatchClassifier(), image, patch_size=3, batch_size=4)
    direct = predict_scene(lambda b: b[:, 1, 1], image, patch_size=3)
    np.testing.assert_array_equal(flat, direct)
    np.testing.assert_allclose(flat, image)


def test_smooth_probabilities_matches_the_study_loop():
    rng = np.random.default_rng(1)
    p = rng.dirichlet(np.ones(3), (4, 5))
    out = smooth_probabilities(p, window=3, strength=0.5)
    ref = p.copy()
    for r in range(4):
        for c in range(5):
            nb = [
                p[r + dr, c + dc]
                for dr in (-1, 0, 1)
                for dc in (-1, 0, 1)
                if (dr or dc) and 0 <= r + dr < 4 and 0 <= c + dc < 5
            ]
            ref[r, c] = 0.5 * p[r, c] + 0.5 * np.mean(nb, axis=0)
    ref /= ref.sum(-1, keepdims=True)
    np.testing.assert_allclose(out, ref)
    np.testing.assert_allclose(smooth_probabilities(np.stack([p, p]))[1], ref)
    sharp = np.zeros((64, 64, 8))
    sharp[..., 0] = 1.0
    sharp[::3, ::5] = np.eye(8)[3]
    assert (smooth_probabilities(sharp, window=9) >= 0).all()

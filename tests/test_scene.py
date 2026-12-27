"""Scene evaluation and the clauq-scene command."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from clauq.conformal import prediction_sets
from clauq.spatial import evaluate_scene, spatial_scores


@pytest.fixture
def scene():
    rng = np.random.default_rng(42)
    p = rng.dirichlet([1, 2, 3], size=(19, 20))
    y = rng.integers(1, 4, size=p.shape[:2])
    cal = np.indices(y.shape)[0] % 3 == 0
    return p, y, cal, ~cal


@pytest.mark.parametrize("method", ["aps", "lac", "raps", "saps"])
def test_tile_equivalence(scene, method):
    p, y, c, e = scene
    s = spatial_scores(p, 5, method=method)
    expected = prediction_sets(s[c], y[c] - 1, s.reshape(-1, 3), alpha=0.05)
    maps, report = evaluate_scene(*scene, method=method, window=5, tile_rows=2)
    np.testing.assert_array_equal(maps["sets"], expected.reshape(p.shape))
    np.testing.assert_array_equal(maps["uncertain"], maps["sets"].sum(2) != 1)
    assert report["evaluation_pixels"] == e.sum()


def test_evaluation_labels_never_calibrate(scene):
    p, y, c, e = scene
    before, _ = evaluate_scene(*scene)
    y[e] = y[e] % 3 + 1
    after, _ = evaluate_scene(p, y, c, e)
    for key in before:
        np.testing.assert_array_equal(before[key], after[key])


def test_invalid_masks(scene):
    p, y, c, e = scene
    with pytest.raises(ValueError, match="disjoint"):
        evaluate_scene(p, y, c, c)
    y[c] = 0
    with pytest.raises(ValueError, match="labels"):
        evaluate_scene(p, y, c, e)


def test_scene_command(scene, tmp_path):
    p, y, c, e = scene
    src = tmp_path / "inputs.npz"
    dst = tmp_path / "output"
    np.savez(src, probabilities=p, labels=y, calibration=c, evaluation=e)
    # The script sits next to the interpreter in a venv that is not on PATH.
    command = shutil.which("clauq-scene") or str(
        Path(sys.executable).parent / "clauq-scene"
    )
    subprocess.run([command, str(src), str(dst)], check=True)
    with np.load(dst / "maps.npz") as result:
        assert result["sets"].shape == p.shape
        np.testing.assert_array_equal(result["prediction"], p.argmax(2) + 1)
    report = json.loads((dst / "report.json").read_text())
    assert sum(report["class_counts"]) == e.sum()


def test_repeated_scores_do_not_depend_on_tile_height():
    rng = np.random.default_rng(1)
    p = rng.integers(0, 3, (100, 100, 3)) + 0.1
    p /= p.sum(2, keepdims=True)
    c = np.indices(p.shape[:2])[0] % 3 == 0
    y = rng.integers(1, 4, c.shape)
    full, _ = evaluate_scene(p, y, c, ~c, tile_rows=128)
    tiled, _ = evaluate_scene(p, y, c, ~c, tile_rows=4)
    np.testing.assert_array_equal(full["sets"], tiled["sets"])

"""Exercise the installed clauq wheel with tiny offline classification tasks."""

import json
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits, load_iris, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from clauq.benchmark import compare
from clauq.conformal import SplitConformalClassifier, multi_cp
from clauq.ensemble import ensemble_report
from clauq.scene import evaluate_scene
from clauq.spatial import spatial_split


def check_table(loader):
    X, y = loader(return_X_y=True)
    train, held = train_test_split(
        np.arange(len(y)), test_size=0.4, random_state=7, stratify=y
    )
    cal, test = train_test_split(held, test_size=0.5, random_state=8, stratify=y[held])
    models = [
        RandomForestClassifier(n_estimators=16, n_jobs=1, random_state=i).fit(
            X[train], y[train]
        )
        for i in range(2)
    ]
    a, b = (np.stack([m.predict_proba(X[idx]) for m in models]) for idx in (cal, test))
    result = compare(a[0], y[cal], b[0], y[test], alpha=0.1)
    assert len(result["methods"]) == 6
    wrapper = SplitConformalClassifier(models[0]).fit(
        X[train], y[train], calibration=(X[cal], y[cal])
    )
    mask = wrapper.predict_set(X[test], alpha=0.1)
    hits = mask[np.arange(len(test)), y[test]]
    assert np.isclose(hits.mean(), result["methods"]["lac"]["coverage"])
    joint = multi_cp(a, y[cal], b, alpha=0.1)
    assert joint.shape == mask.shape
    ensemble = ensemble_report(b)
    np.testing.assert_allclose(
        ensemble["total"], ensemble["aleatoric"] + ensemble["epistemic"], atol=1e-10
    )
    return {
        "rows": len(y),
        "evaluation": len(test),
        "joint_mean_size": float(joint.sum(1).mean()),
        "mean_flip_rate": float(ensemble["flip_rate"].mean()),
        **result,
    }


def check_scene():
    rows, cols = np.indices((120, 120))
    y = 1 + (rows // 25 + cols // 20) % 3
    X = np.eye(3)[y - 1] + np.random.default_rng(8).normal(0, 0.55, (*y.shape, 3))
    masks = spatial_split(y)
    train = masks["train"]
    model = RandomForestClassifier(n_estimators=16, n_jobs=1, random_state=4).fit(
        X[train], y[train]
    )
    p = model.predict_proba(X.reshape(-1, 3)).reshape(X.shape)
    full, report = evaluate_scene(
        p, y, masks["calibration"], masks["evaluation"], window=5
    )
    tiled, _ = evaluate_scene(
        p, y, masks["calibration"], masks["evaluation"], window=5, tile_rows=13
    )
    for key in full:
        np.testing.assert_array_equal(full[key], tiled[key])
    return report


if __name__ == "__main__":
    start = time.monotonic()
    for command in ("clauq-scene", "clauq-run"):
        subprocess.run([command, "--help"], check=True, stdout=subprocess.DEVNULL)
    results = {
        "python": platform.python_version(),
        "versions": {
            pkg: version(pkg) for pkg in ("clauq", "numpy", "scipy", "scikit-learn")
        },
    }
    for loader in (load_iris, load_wine, load_digits):
        results[loader.__name__[5:]] = check_table(loader)
    results["simulated_scene"] = check_scene()
    results["example_seconds"] = time.monotonic() - start
    Path("smoke.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    print("Four CPU use cases passed", flush=True)

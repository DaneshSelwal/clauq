"""Prediction sets and evaluation for a complete classified scene."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.utils.validation import check_is_fitted

from .._base import UncertaintyMethod, UncertaintyResult, check_alpha
from .._validation import probabilities as check_probabilities
from .._version import __version__
from ..conformal import quantile
from ..metrics import classification_report, set_report
from .smoothing import sacp_scores, spatial_scores


def _row_scorer(p, *, method, window, strength, seed, tile_rows):
    """Return a function that yields (rows, scores) over the scene from top to bottom."""

    # Include a halo so a tile boundary never truncates a neighbourhood.
    def tiles():
        for start in range(0, len(p), tile_rows):
            stop = min(start + tile_rows, len(p))
            top = max(0, start - window // 2)
            bottom = min(stop + window // 2, len(p))
            s = spatial_scores(p[top:bottom], window, strength, method)
            yield slice(start, stop), s[start - top : stop - top]

    # Stage 02 draws once per pixel across the whole scene. The full cube
    # also preserves the notebook's floating-point order at boundaries.
    full = sacp_scores(p, window, strength, seed=seed) if method == "sacp" else None

    def scores_by_row():
        if full is not None:
            yield slice(None), full
        else:
            yield from tiles()

    return scores_by_row


def _true_scores(rows_and_scores, y, cal):
    """Collect the scores of the true labels (1 to C) on the calibration pixels."""
    chunks = []
    for rows, s in rows_and_scores:
        mask = cal[rows]
        i, j = np.nonzero(mask)
        chunks.append(s[i, j, y[rows][mask] - 1])
    return np.concatenate(chunks)


def _apply(rows_and_scores, true_scores, labels, shape, alpha, class_conditional):
    """Threshold every pixel. labels are the zero-based calibration classes."""
    if class_conditional:
        q = np.array(
            [quantile(true_scores[labels == i], alpha) for i in range(shape[-1])]
        )
    else:
        q = quantile(true_scores, alpha)
    sets = np.empty(shape, dtype=bool)
    for rows, s in rows_and_scores:
        sets[rows] = s <= q
    return sets


def _check_window(window, tile_rows):
    if (
        not isinstance(tile_rows, int)
        or tile_rows < 1
        or not isinstance(window, int)
        or window < 3
        or window % 2 == 0
    ):
        raise ValueError("Use positive tile_rows and an odd window >= 3")


class _SceneMethod(UncertaintyMethod):
    def _scorer(self, p):
        raise NotImplementedError

    def fit(self, X, y):
        """Calibrate on the labelled pixels of a scene.

        X holds probabilities shaped (height, width, classes). y is a label map with 1
        to C on the calibration pixels and 0 everywhere else. Leave evaluation labels
        out of y.
        """
        p = check_probabilities(X, 3)
        y = np.asarray(y)
        if (
            y.shape != p.shape[:2]
            or y.dtype.kind not in "iu"
            or y.min() < 0
            or y.max() > p.shape[2]
            or not y.any()
        ):
            raise ValueError(
                "Use a label map with 1 through C on calibration pixels, zero elsewhere"
            )
        cal = y > 0
        self.true_scores_ = _true_scores(self._scorer(p)(), y, cal)
        self.y_cal_ = y[cal] - 1
        self.classes_ = np.arange(1, p.shape[2] + 1)
        return self

    def predict_proba(self, X):
        """Return the given probabilities."""
        check_is_fitted(self, "true_scores_")
        p = check_probabilities(X, 3)
        if p.shape[2] != len(self.classes_):
            raise ValueError(f"Expected {len(self.classes_)} class columns")
        return p

    def predict_result(self, X, alpha=0.1):
        """Return label, set and set size maps for the whole scene."""
        alpha = check_alpha(alpha)
        p = self.predict_proba(X)
        sets = _apply(
            self._scorer(p)(),
            self.true_scores_,
            self.y_cal_,
            p.shape,
            alpha,
            self.class_conditional,
        )
        size = sets.sum(-1)
        return UncertaintyResult(
            method=self.name,
            alpha=alpha,
            prediction=self.classes_[p.argmax(-1)],
            probabilities=p,
            sets=sets,
            uncertainty={"set_size": size, "uncertain": size != 1},
        )


class SmoothedConformal(_SceneMethod):
    """Split conformal sets from deterministic scores smoothed over valid neighbours."""

    name = "smoothed"
    input = "scene"

    def __init__(
        self,
        *,
        score="aps",
        window=3,
        strength=0.5,
        class_conditional=False,
        tile_rows=128,
    ):
        self.score = score
        self.window = window
        self.strength = strength
        self.class_conditional = class_conditional
        self.tile_rows = tile_rows

    def _scorer(self, p):
        if self.score == "sacp":
            raise ValueError("Use the SACP class for randomized scores")
        _check_window(self.window, self.tile_rows)
        return _row_scorer(
            p,
            method=self.score,
            window=self.window,
            strength=self.strength,
            seed=None,
            tile_rows=self.tile_rows,
        )


class SACP(_SceneMethod):
    """Spatial-aware conformal prediction with one random draw per pixel (stage 02).

    Fit and predict on the same whole scene, so that each pixel keeps its draw.
    """

    name = "sacp"
    input = "scene"

    def __init__(self, *, window=3, strength=0.5, seed=42, class_conditional=False):
        self.window = window
        self.strength = strength
        self.seed = seed
        self.class_conditional = class_conditional

    def _scorer(self, p):
        return _row_scorer(
            p,
            method="sacp",
            window=self.window,
            strength=self.strength,
            seed=self.seed,
            tile_rows=None,
        )


def evaluate_scene(
    probabilities,
    labels,
    calibration,
    evaluation,
    *,
    alpha=0.05,
    window=3,
    strength=0.5,
    method="aps",
    tile_rows=128,
    seed=42,
    class_conditional=False,
):
    """Return full-scene maps and a held-out report.

    Probability column j corresponds to label j+1. The two masks must be
    disjoint and labelled. Use the same partitions used to train the model.
    """
    p = np.asarray(probabilities)
    y, cal, test = map(np.asarray, (labels, calibration, evaluation))
    if (
        p.ndim != 3
        or min(p.shape) == 0
        or any(x.shape != p.shape[:2] for x in (y, cal, test))
    ):
        raise ValueError("Expected a probability cube and matching 2D maps")
    if (
        cal.dtype.kind != "b"
        or test.dtype.kind != "b"
        or not cal.any()
        or not test.any()
        or (cal & test).any()
    ):
        raise ValueError(
            "Use disjoint nonempty boolean calibration and evaluation masks"
        )
    if (
        y.dtype.kind not in "iu"
        or y.min() < 0
        or y.max() > p.shape[2]
        or (y[cal | test] == 0).any()
    ):
        raise ValueError(
            "Use labels 1 through C on held-out pixels, zero for unlabelled pixels"
        )
    _check_window(window, tile_rows)
    if not 0 < alpha < 1:
        raise ValueError("Expected 0 < alpha < 1")

    scores_by_row = _row_scorer(
        p,
        method=method,
        window=window,
        strength=strength,
        seed=seed,
        tile_rows=tile_rows,
    )
    true_scores = _true_scores(scores_by_row(), y, cal)
    sets = _apply(
        scores_by_row(), true_scores, y[cal] - 1, p.shape, alpha, class_conditional
    )
    size = sets.sum(axis=2, dtype=np.int32)
    maps = {
        "prediction": p.argmax(2).astype(np.int32) + 1,
        "sets": sets,
        "set_size": size,
        "uncertain": size != 1,
    }
    truth = y[test] - 1
    report = {
        "method": method,
        "class_conditional": class_conditional,
        "seed": seed if method == "sacp" else None,
        "window": window,
        "strength": strength,
        "calibration_pixels": int(cal.sum()),
        "evaluation_pixels": int(test.sum()),
        "class_counts": np.bincount(truth.astype(int), minlength=p.shape[2]).tolist(),
        "classification": classification_report(truth, p[test]),
        "prediction_sets": set_report(truth, sets[test], alpha=alpha),
    }
    return maps, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"clauq {__version__}")
    parser.add_argument("scene", type=Path)
    parser.add_argument(
        "output", type=Path, help="New directory for maps.npz and report.json"
    )
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument(
        "--method", choices=["sacp", "aps", "lac", "raps", "saps"], default="aps"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--class-conditional", action="store_true")
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--strength", type=float, default=0.5)
    parser.add_argument("--tile-rows", type=int, default=128)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    with np.load(args.scene, allow_pickle=False) as data:
        keys = ["probabilities", "labels", "calibration", "evaluation"]
        missing = set(keys) - set(data.files)
        if missing:
            parser.error(f"Missing arrays: {sorted(missing)}")
        maps, report = evaluate_scene(
            *(data[k] for k in keys),
            alpha=args.alpha,
            window=args.window,
            strength=args.strength,
            method=args.method,
            tile_rows=args.tile_rows,
            seed=args.seed,
            class_conditional=args.class_conditional,
        )
    args.output.mkdir(parents=True)
    np.savez_compressed(args.output / "maps.npz", **maps)
    text = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "report.json").write_text(text + "\n", encoding="utf-8")
    print(text)

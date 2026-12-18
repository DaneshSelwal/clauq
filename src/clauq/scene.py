"""Prediction sets and evaluation for a complete classified scene."""

import argparse
import json
from pathlib import Path

import numpy as np

from ._version import __version__
from .conformal import quantile
from .metrics import classification_report, set_report
from .spatial import sacp_scores, spatial_scores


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
    if (
        not isinstance(tile_rows, int)
        or tile_rows < 1
        or not isinstance(window, int)
        or window < 3
        or window % 2 == 0
    ):
        raise ValueError("Use positive tile_rows and an odd window >= 3")
    if not 0 < alpha < 1:
        raise ValueError("Expected 0 < alpha < 1")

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

    chunks = []
    for rows, s in scores_by_row():
        mask = cal[rows]
        i, j = np.nonzero(mask)
        chunks.append(s[i, j, y[rows][mask] - 1])
    true_scores = np.concatenate(chunks)
    if class_conditional:
        labels = y[cal] - 1
        q = np.array(
            [quantile(true_scores[labels == i], alpha) for i in range(p.shape[-1])]
        )
    else:
        q = quantile(true_scores, alpha)
    sets = np.empty(p.shape, dtype=bool)
    for rows, s in scores_by_row():
        sets[rows] = s <= q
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

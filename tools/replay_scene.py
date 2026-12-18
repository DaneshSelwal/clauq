"""Evaluate a DIAS or 6-Band model with the study's calibration protocol."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from clauq.conformal import conformal_sets
from clauq.metrics import set_report
from clauq.scene import evaluate_scene
from clauq.spatial import predict_scene, spatial_split


def load_scene(dataset, folder):
    """Load the original Kaggle files with the per-band stage 00 transforms."""
    if dataset == "6_band":

        def csv(name):
            return np.loadtxt(
                folder / name, delimiter=",", skiprows=1, dtype=np.float32
            )

        x = csv("data.csv").reshape(330, 307, 6)
        y = csv("ref.csv").reshape(330, 307).astype(int)
        return (x - x.min((0, 1))) / np.maximum(np.ptp(x, axis=(0, 1)), 1e-8), y

    def mat(name):
        return next(
            v for k, v in loadmat(folder / name).items() if not k.startswith("_")
        )

    x = mat("k001.mat").astype(np.float32)
    y = mat("k002.mat").astype(int)
    for i in range(x.shape[2]):
        band = x[:, :, i]
        lo, hi = np.percentile(band, [2.0, 98.0])
        x[:, :, i] = (np.clip(band, lo, hi) - lo) / max(hi - lo, 1e-8)
    return x, y


def evaluate(p, y):
    masks = spatial_split(y)
    c, e = masks["calibration"], masks["evaluation"]
    yc, ye = y[c] - 1, y[e] - 1
    a, b = p[c].astype(float), p[e].astype(float)
    a /= a.sum(1, keepdims=True)
    b /= b.sum(1, keepdims=True)
    methods = {}
    for key, kwargs in [
        ("SplitConformal", {}),
        ("ClassConditionalConformal", {"groups": np.arange(a.shape[1])}),
        ("RC3P", {"method": "rc3p"}),
    ]:
        methods[key] = set_report(
            ye, conformal_sets(a, yc, b, alpha=0.05, **kwargs), alpha=0.05
        )
    for window in [3, 5, 7, 9]:
        _, report = evaluate_scene(p, y, c, e, method="sacp", window=window, seed=42)
        methods[f"SACP_{window}"] = report["prediction_sets"]
    return {
        "calibration": int(c.sum()),
        "evaluation": int(e.sum()),
        "support": report["class_counts"],
        "methods": methods,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["dias", "6_band"])
    parser.add_argument("model", choices=["AlexNet", "GFNet", "ViT"])
    parser.add_argument("output", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--cache", type=Path, help="Existing NPZ with probabilities and labels"
    )
    source.add_argument("--weights", type=Path, help="Study checkpoint")
    parser.add_argument("--data", type=Path, help="Folder of extracted Kaggle files")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output folder")
    if args.cache:
        with np.load(args.cache, allow_pickle=False) as d:
            p, y = d["probabilities"], d["labels"]
    else:
        if not args.data:
            parser.error("--weights requires --data")
        import tensorflow as tf

        from clauq.models import build_model

        x, y = load_scene(args.dataset, args.data)
        model = build_model(
            args.model, (9, 9, x.shape[-1]), int(y.max()), weights=args.weights
        )
        fn = tf.function(
            lambda batch: model(batch, training=False),
            input_signature=[tf.TensorSpec((None, 9, 9, x.shape[-1]), tf.float32)],
        )
        p = predict_scene(fn, x)
    expected = {"dias": (512, 512, 8), "6_band": (330, 307, 7)}[args.dataset]
    if p.shape != expected or y.shape != p.shape[:2]:
        parser.error("Unexpected scene geometry")
    result = dict(dataset=args.dataset, model=args.model, **evaluate(p, y))
    args.output.mkdir(parents=True)
    if not args.cache:
        np.savez_compressed(args.output / "scene.npz", probabilities=p, labels=y)
    (args.output / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for key, row in result["methods"].items():
        print(key, round(row["coverage"], 6), round(row["mean_size"], 4))


if __name__ == "__main__":
    main()

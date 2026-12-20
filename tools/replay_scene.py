"""Evaluate a study model on one of its scenes with the study's calibration protocol."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from clauq.conformal import conformal_sets
from clauq.metrics import set_report
from clauq.scene import evaluate_scene
from clauq.spatial import predict_scene, spatial_split

# Kaggle file names (the study's anonymised k00x files), scene size and bands per dataset.
SCENES = {
    "dias": (512, 512, 8),
    "6_band": (330, 307, 6),
    "372_band": (1101, 566, 372),
    "achla_multi_temporal": (964, 1028, 32),
    "hisar_3mts": (1733, 2647, 4),
    "hissar_25": (722, 1014, 4),
    "indian_pines": (145, 145, 220),
    "multispectral": (330, 307, 108),
    "pavia_university": (610, 340, 103),
}


def _csv(path):
    try:
        import pandas as pd

        return pd.read_csv(path).to_numpy(dtype=np.float32)
    except ImportError:
        return np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32)


def _mat(path, key=None):
    d = loadmat(path)
    if key in d:
        return d[key]
    return next(v for k, v in d.items() if not k.startswith("_"))


def _stretch(x, nodata=None):
    """Per-band 2-98 percentile stretch to [0, 1]; nodata pixels are ignored and set to 0."""
    for i in range(x.shape[2]):
        band = x[:, :, i]
        valid = (
            np.isfinite(band)
            if nodata is None
            else (band != nodata) & np.isfinite(band)
        )
        if nodata is not None and not valid.any():
            x[:, :, i] = 0.0
            continue
        lo, hi = np.percentile(band if nodata is None else band[valid], [2.0, 98.0])
        out = (np.clip(band, lo, hi) - lo) / max(hi - lo, 1e-8)
        if nodata is not None:
            out[~valid] = 0.0
        x[:, :, i] = out
    return x


def load_scene(dataset, folder):
    """Load the study's input files with each dataset's stage 00 transform.

    Files are the study's Kaggle uploads (k001, k002, ...); Indian Pines uses the original
    Indian_pines.mat and Indian_pines_gt.mat (220 bands, not the corrected 200-band cube).
    """
    folder = Path(folder)
    h, w, b = SCENES[dataset]
    if dataset == "6_band":
        x = _csv(folder / "data.csv").reshape(h, w, b)
        y = _csv(folder / "ref.csv").reshape(h, w).astype(int)
        return (x - x.min((0, 1))) / np.maximum(np.ptp(x, axis=(0, 1)), 1e-8), y
    nodata = None
    if dataset == "achla_multi_temporal":
        vv, vh = _csv(folder / "k001.csv"), _csv(folder / "k002.csv")
        x = np.concatenate([vv, vh], axis=-1).reshape(h, w, b)
        del vv, vh
        y = _csv(folder / "k003.csv").reshape(h, w)
    elif dataset == "hisar_3mts":
        x = np.fromfile(folder / "k001.tif", dtype=np.uint16).reshape(b, h, w)
        x = np.moveaxis(x, 0, -1).astype(np.float32)
        y = np.fromfile(folder / "k002.tif", dtype=np.uint8).reshape(h, w)
    elif dataset == "hissar_25":
        x = _mat(folder / "k001.mat", "datas").astype(np.float32).reshape(h, w, b)
        y = _csv(folder / "k002.csv").reshape(h, w)
    elif dataset == "multispectral":
        x = _csv(folder / "k001.csv").reshape(h, w, b)
        y = _csv(folder / "k002.csv").reshape(h, w)
    elif dataset == "indian_pines":
        x = _mat(folder / "Indian_pines.mat", "indian_pines").astype(np.float32)
        y = _mat(folder / "Indian_pines_gt.mat", "indian_pines_gt")
    else:
        keys = {
            "372_band": ("full", "full_gt"),
            "pavia_university": ("paviaU", "paviaU_gt"),
        }
        data_key, label_key = keys.get(dataset, (None, None))
        x = np.asarray(_mat(folder / "k001.mat", data_key), dtype=np.float32)
        y = _mat(folder / "k002.mat", label_key)
        if dataset == "372_band":
            x, y = x.reshape(h, w, b), np.asarray(y).reshape(h, w)
            nodata = -9999.0
    y = np.asarray(y).astype(int)
    if x.shape != (h, w, b) or y.shape != (h, w):
        raise ValueError(f"Unexpected {dataset} geometry {x.shape} / {y.shape}")
    return _stretch(x, nodata), y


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
    parser.add_argument("dataset", choices=list(SCENES))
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
    if p.shape[:2] != SCENES[args.dataset][:2] or y.shape != p.shape[:2]:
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

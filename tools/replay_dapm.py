"""Replay the study's DAPM stages (08 training, 09 uncertainty, 10 conformal) with clauq.

replay: load the study's trained DAPM weights and recompute stages 09 and 10.
train:  train a new DAPM with clauq (stage 08) on the same split, then run 09 and 10.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from replay_scene import SCENES, load_scene
from sklearn.model_selection import train_test_split

from clauq.benchmark import clustered_sets
from clauq.conformal import conformal_sets
from clauq.ensemble import flip_rate
from clauq.metrics import set_report
from clauq.spatial import spatial_split

KEYS = {"AlexNet": "AlexNet_CNN", "GFNet": "GFNet", "ViT": "ViT_UNet"}
ALPHA = 0.05


def patches(x, coords, size=9):
    pad = size // 2
    padded = np.pad(x, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(padded, (size, size), axis=(0, 1))
    return np.ascontiguousarray(
        win[coords[:, 0], coords[:, 1]].transpose(0, 2, 3, 1), dtype=np.float32
    )


def stage10(model, x, y, masks, seed=42):
    """Split, class-conditional, RC3P, clustered (latent, k=4) and RAPS at alpha 0.05."""
    c, e = masks["calibration"], masks["evaluation"]
    xc, xe = patches(x, np.argwhere(c)), patches(x, np.argwhere(e))
    yc, ye = y[c] - 1, y[e] - 1
    a, b = model.predict_proba(xc), model.predict_proba(xe)
    k = a.shape[1]
    sets = {
        "SplitConformal": conformal_sets(a, yc, b, ALPHA),
        "ClassConditionalConformal": conformal_sets(
            a, yc, b, ALPHA, groups=np.arange(k)
        ),
        "RC3P": conformal_sets(a, yc, b, ALPHA, "rc3p"),
        "ClusteredConformal": clustered_sets(
            a,
            yc,
            b,
            ALPHA,
            clusters=4,
            random_state=seed,
            features=model.transform(xc),
        ),
        "RAPS": conformal_sets(a, yc, b, ALPHA, "raps", random_state=seed),
    }
    out = {}
    for name, s in sets.items():
        r = set_report(ye, s, alpha=ALPHA)
        r["mean_per_class_coverage"] = float(
            np.nanmean([s[ye == j, j].mean() for j in range(k) if (ye == j).any()])
        )
        out[name] = r
    return out


def stage09(model, x, y, test, n_samples=30, threshold=0.05, seed=42, rows=8):
    """Flip-rate uncertainty over every pixel, as in the study's stage 09 summary."""
    h, w, _ = x.shape
    pred = np.empty(h * w, int)
    rate = np.empty(h * w)
    gap = np.empty(h * w)
    t0 = time.perf_counter()
    for r0 in range(0, h, rows):
        coords = np.argwhere(np.ones((min(rows, h - r0), w), bool)) + [r0, 0]
        draws = model.sample(patches(x, coords), n_samples, seed=seed + r0)
        f = flip_rate(draws, threshold)
        ids = coords[:, 0] * w + coords[:, 1]
        pred[ids], rate[ids], gap[ids] = f["prediction"], f["flip_rate"], f["gap"]
    # The study scores accuracy on held-out test pixels (calibration and evaluation).
    lab = test.ravel()
    truth = y.ravel()[lab] - 1
    unc = rate > threshold
    per_class = [
        {
            "class_id": j,
            "accuracy": float(np.mean(pred[lab][truth == j] == j)),
            "uncertainty_rate": float(np.mean(unc[lab][truth == j])),
        }
        for j in range(int(truth.max()) + 1)
        if (truth == j).any()
    ]
    return {
        "n_samples": n_samples,
        "p_threshold": threshold,
        "overall_accuracy_labeled": float(np.mean(pred[lab] == truth)),
        "uncertain_count": int(unc.sum()),
        "uncertain_rate": float(unc.mean()),
        "mean_p_value": float(rate.mean()),
        "median_p_value": float(np.median(rate)),
        "mean_top1_top2_gap": float(gap.mean()),
        "mean_per_class_accuracy": float(np.mean([r["accuracy"] for r in per_class])),
        "mean_per_class_uncertainty": float(
            np.mean([r["uncertainty_rate"] for r in per_class])
        ),
        "per_class": per_class,
        "runtime_sec": time.perf_counter() - t0,
    }


def train(backbone, x, y, masks, epochs, seed=42):
    """Stage 08 data: labelled train/validation pixels and 20,000 unlabelled pixels."""
    from clauq.dapm import DAPM

    xs = patches(x, np.argwhere(masks["train"]))
    ys = y[masks["train"]] - 1
    xv = patches(x, np.argwhere(masks["validation"]))
    yv = y[masks["validation"]] - 1
    free = np.argwhere(y == 0)
    if len(free) > 20000:
        free = free[np.random.default_rng(seed).choice(len(free), 20000, replace=False)]
    xt = patches(x, free)
    xt, xtv = train_test_split(xt, test_size=0.10, random_state=seed, shuffle=True)
    model = DAPM(backbone, int(y.max()))
    model.fit(
        xs,
        ys,
        xt,
        validation=(xv, yv),
        target_validation=xtv,
        stage1_epochs=epochs,
        stage2_epochs=epochs,
        seed=seed,
        verbose=False,
    )
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["replay", "train"])
    parser.add_argument("dataset", choices=list(SCENES))
    parser.add_argument("model", choices=list(KEYS))
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--weights", type=Path, required=True, help="Backbone checkpoint"
    )
    parser.add_argument(
        "--dapm", type=Path, help="Folder of study DAPM weights (replay)"
    )
    parser.add_argument("--config", type=Path, help="Study DAPM config JSON (replay)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--skip-09", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output folder")

    from clauq.dapm import DAPM
    from clauq.models import build_model

    x, y = load_scene(args.dataset, args.data)
    backbone = build_model(
        args.model, (9, 9, x.shape[-1]), int(y.max()), weights=args.weights
    )
    masks = spatial_split(y)
    result = {"dataset": args.dataset, "model": args.model, "mode": args.mode}
    if args.mode == "replay":
        if not args.dapm:
            parser.error("replay needs --dapm")
        model = DAPM.load(backbone, args.dapm, KEYS[args.model], config=args.config)
    else:
        t0 = time.perf_counter()
        model = train(backbone, x, y, masks, args.epochs)
        result["stage08"] = {
            "history": model.history_,
            "runtime_sec": time.perf_counter() - t0,
        }
        model.save(args.output / "weights", KEYS[args.model])
    test = masks["calibration"] | masks["evaluation"]
    pred = model.predict_proba(patches(x, np.argwhere(test))).argmax(1)
    result["dapm_test_accuracy"] = float(np.mean(pred == y[test] - 1))
    result["stage10"] = stage10(model, x, y, masks)
    if not args.skip_09:
        result["stage09"] = stage09(
            model, x, y, masks["calibration"] | masks["evaluation"], args.samples
        )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, r in result["stage10"].items():
        print(name, round(r["coverage"], 6), round(r["mean_size"], 4))
    if "stage09" in result:
        s = result["stage09"]
        print("stage09", s["overall_accuracy_labeled"], s["uncertain_rate"])


if __name__ == "__main__":
    main()

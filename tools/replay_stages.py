"""Recompute study stages 04 (CREDIT), 05 (CreDE), 07 (Multi-CP) and 11 (spatial
Multi-CP) on DIAS or 6-Band with clauq, from the study's trained checkpoints.

Each stage writes one JSON file into the output folder.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from replay_dapm import patches
from replay_scene import SCENES, load_scene
from sklearn.metrics import log_loss

from clauq.conformal import multi_cp
from clauq.ensemble import credit_uncertainty, ensemble_report
from clauq.spatial import smooth_probabilities, spatial_split

KEYS = {"AlexNet": "AlexNet_CNN", "GFNet": "GFNet", "ViT": "ViT_UNet"}
ALPHA = 0.05
# Multi-CP reference scores: RAPS with k_reg 5 and lambda 0.05, SAPS with gamma 0.3.
SCORES = {
    "RAPS": {"method": "raps", "penalty": 0.05, "k_reg": 5, "penalty_offset": True},
    "SAPS": {"method": "saps", "weight": 0.3},
}


def interval_report(sets, y):
    hit = sets[np.arange(len(y)), y]
    k = sets.shape[1]
    return {
        "coverage": float(hit.mean()),
        "mean_size": float(sets.sum(1).mean()),
        "mean_class_coverage": float(
            np.nanmean(
                [hit[y == c].mean() if (y == c).any() else np.nan for c in range(k)]
            )
        ),
    }


def scene_predict(fn, x, rows=16):
    """Apply fn to every pixel's patch, a few image rows at a time."""
    h, w, _ = x.shape
    out = []
    for r0 in range(0, h, rows):
        coords = np.argwhere(np.ones((min(rows, h - r0), w), bool)) + [r0, 0]
        out.append(fn(patches(x, coords)))
    return np.concatenate(out, axis=-2)


def credit(name, folder, x, y, masks):
    from clauq.models.training import credit_predict, credit_student

    student = credit_student(name, (9, 9, x.shape[-1]), int(y.max()))
    student.load_weights(str(folder / f"{KEYS[name]}_CREDIT_best.keras"))
    test = masks["calibration"] | masks["evaluation"]
    yt = y[test] - 1
    o = credit_predict(student, patches(x, np.argwhere(test)), batch_size=512)
    u = credit_uncertainty(o["p_star"], o["p_low"], o["delta_p"], o["au"])
    return {
        "Test_Accuracy": float(np.mean(o["p_star"].argmax(1) == yt)),
        # as in the study: sklearn's log_loss on the model's float32 output, which
        # clips at float32 eps (about 1.2e-7) before taking the log
        "Test_NLL": float(
            log_loss(yt, o["p_star"], labels=np.arange(o["p_star"].shape[1]))
        ),
        "Mean_AU": float(u["aleatoric"].mean()),
        "Mean_EU": float(u["epistemic"].mean()),
        "Mean_TU": float(u["total"].mean()),
        "Credal": interval_report(u["sets"], yt),
    }


def crede(name, folder, x, y, masks):
    import tensorflow as tf

    from clauq.models import build_model

    test = masks["calibration"] | masks["evaluation"]
    xt, yt = patches(x, np.argwhere(test)), y[test] - 1
    members, scene = [], []
    for i in range(1, 6):
        m = build_model(name, (9, 9, x.shape[-1]), int(y.max()))
        m.load_weights(str(folder / f"{KEYS[name]}_ens_{i}_final.keras"))
        fn = tf.function(lambda b, m=m: m(b, training=False), reduce_retracing=True)

        def run(a, fn=fn):
            return np.concatenate(
                [fn(a[j : j + 2048]).numpy() for j in range(0, len(a), 2048)]
            )

        members.append(run(xt))
        scene.append(scene_predict(run, x))
        tf.keras.backend.clear_session()
    test_report = ensemble_report(np.stack(members).astype(float))
    full = ensemble_report(np.stack(scene).astype(float))
    pred = full["mean"].argmax(1)
    return {
        "Mean_AU": float(full["aleatoric"].mean()),
        "Mean_EU": float(full["epistemic"].mean()),
        "Mean_TU": float(full["total"].mean()),
        "Credal": interval_report(test_report["sets"], yt),
        "pixels_per_class": np.bincount(pred, minlength=int(y.max())).tolist(),
    }


def multicp(name, folder, x, y, masks, windows=(3, 5, 7, 9), seed=0):
    from clauq.models.multihead import head_probabilities, load_multihead

    path = folder / f"{KEYS[name]}_MultiHead_best.keras"
    try:
        model = load_multihead(path)
    except Exception:
        # Some uploaded .keras files have a damaged zip directory; the study also saved .h5.
        if not path.with_suffix(".h5").exists():
            raise
        model = load_multihead(path.with_suffix(".h5"))
    h, w, _ = x.shape
    scene = scene_predict(lambda a: head_probabilities(model, a, batch_size=512), x)
    scene = scene.reshape(scene.shape[0], h, w, -1)
    c, e = masks["calibration"], masks["evaluation"]
    yc, ye = y[c] - 1, y[e] - 1
    out = {}

    def variants():
        yield "plain", scene
        for win in windows:
            yield (
                f"spatial_{win}",
                smooth_probabilities(scene, window=win, strength=0.5),
            )

    for key, p in variants():
        p = np.asarray(p, dtype=float)
        sums = p.sum(-1)
        out[f"{key}/check"] = {
            "shape": list(p.shape),
            "nonfinite": int((~np.isfinite(p)).sum()),
            "min": float(np.nanmin(p)),
            "sum_range": [float(np.nanmin(sums)), float(np.nanmax(sums))],
        }
        p = p / p.sum(-1, keepdims=True)
        for score, kw in SCORES.items():
            try:
                sets = multi_cp(
                    p[:, c],
                    yc,
                    p[:, e],
                    ALPHA,
                    decimals=4,
                    holdout=0.05,
                    holdout_seed=42,
                    random_state=seed,
                    **kw,
                )
            except ValueError as err:
                out[f"{key}/{score}"] = {"error": str(err)}
                continue
            out[f"{key}/{score}"] = interval_report(sets, ye)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["credit", "crede", "multicp"])
    parser.add_argument("dataset", choices=list(SCENES))
    parser.add_argument("model", choices=list(KEYS))
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0, help="random state for multicp")
    args = parser.parse_args()
    x, y = load_scene(args.dataset, args.data)
    masks = spatial_split(y)
    fn = {"credit": credit, "crede": crede, "multicp": multicp}[args.stage]
    extra = {"seed": args.seed} if args.stage == "multicp" else {}
    result = fn(args.model, args.checkpoints, x, y, masks, **extra)
    args.output.mkdir(parents=True, exist_ok=True)
    suffix = f"_seed{args.seed}" if args.stage == "multicp" and args.seed else ""
    path = args.output / f"{args.stage}_{args.model}{suffix}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

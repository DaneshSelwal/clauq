"""Compute results with the import paths and functions of clauq 0.2.0.

Run it once with clauq 0.2.0 and once with the new code; ``compare.py`` then checks that
both files hold the same numbers. Only names that exist in 0.2.0 may be used here.

    python tools/parity/cases.py core OUTPUT_DIR EXPECTED_VERSION
    python tools/parity/cases.py models OUTPUT_DIR EXPECTED_VERSION --load-from OLD_DIR

``--load-from`` also loads the files that the 0.2.0 run saved.
"""

import argparse
import contextlib
import importlib
import io
import json
import pickle
import sys
from pathlib import Path

import data
import numpy as np

MODULES = {
    "core": (
        "conformal",
        "benchmark",
        "ensemble",
        "metrics",
        "pipeline",
        "scene",
        "spatial",
    ),
    # The TensorFlow groups run as separate jobs.
    "models": ("models",),
    "training": ("training",),
    "multihead": ("multihead",),
    "dapm": ("dapm",),
}
CASES = {group: {} for group in MODULES}
COVERS = {group: {} for group in MODULES}


def case(group, *covers):
    """Register a case. covers lists the 0.2.0 names whose results it compares."""

    def add(fn):
        CASES[group][fn.__name__] = fn
        COVERS[group][fn.__name__] = covers
        return fn

    return add


def flat(value, prefix=""):
    """Flatten nested dicts and lists into named arrays."""
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            out.update(flat(v, f"{prefix}/{k}" if prefix else str(k)))
        return out
    if isinstance(value, list | tuple):
        return flat(dict(enumerate(value)), prefix)
    if value is None:
        value = "None"
    return {prefix: np.asarray(value)}


def command(module, argv):
    """Run a command-line entry point and return what it prints."""
    main = importlib.import_module(module).main
    old, sys.argv = sys.argv, ["command", *map(str, argv)]
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            main()
    finally:
        sys.argv = old
    return json.loads(out.getvalue())


# --- Core -----------------------------------------------------------------------------


@case(
    "core",
    "conformal.scores",
    "conformal.quantile",
    "conformal.probabilities",
    "conformal.indices",
)
def scores(work, load):
    from clauq import conformal as c

    cal, y, _, _ = data.tabular()
    out = {
        "probabilities": c.probabilities(cal),
        "indices": c.indices(y, *cal.shape),
        "quantile": [c.quantile(cal[:, 0], a) for a in (0.001, *data.ALPHAS)],
    }
    for m in ("lac", "aps", "raps", "saps"):
        out[m] = c.scores(cal, m)
        out[f"{m}_random"] = c.scores(cal, m, rng=np.random.default_rng(1))
    out["raps_study"] = c.scores(
        cal,
        "raps",
        penalty=0.05,
        k_reg=3,
        penalty_offset=True,
        rng=np.random.default_rng(2),
    )
    out["saps_study"] = c.scores(cal, "saps", weight=0.3)
    return out


@case("core", "conformal.conformal_sets", "conformal.prediction_sets")
def split(work, load):
    from clauq.conformal import conformal_sets, prediction_sets

    cal, y, test, _ = data.tabular()
    out = {"precomputed": prediction_sets(1 - cal, y, 1 - test, 0.1)}
    for a in data.ALPHAS:
        for m in ("lac", "aps", "raps", "saps"):
            out[f"{m}/{a}"] = conformal_sets(cal, y, test, a, m)
            out[f"{m}_random/{a}"] = conformal_sets(cal, y, test, a, m, random_state=3)
        out[f"raps_options/{a}"] = conformal_sets(
            cal, y, test, a, "raps", penalty=0.05, k_reg=2, random_state=4
        )
        out[f"saps_options/{a}"] = conformal_sets(cal, y, test, a, "saps", weight=0.3)
    return out


@case("core", "conformal.conformal_sets")
def class_conditional(work, load):
    from clauq.conformal import conformal_sets

    cal, y, test, _ = data.tabular()
    groups = np.arange(cal.shape[1])
    return {
        f"{m}/{a}": conformal_sets(cal, y, test, a, m, groups=groups)
        for a in data.ALPHAS
        for m in ("lac", "aps")
    }


@case("core", "benchmark.clustered_sets")
def clustered(work, load):
    from clauq.benchmark import clustered_sets

    cal, y, test, _ = data.tabular()
    out = {}
    for a in data.ALPHAS:
        out[f"default/{a}"] = clustered_sets(cal, y, test, a)
        out[f"features/{a}"] = clustered_sets(
            cal, y, test, a, clusters=3, random_state=5, features=cal[:, :2] ** 2
        )
    return out


@case("core", "conformal.rc3p_sets")
def rc3p(work, load):
    from clauq.conformal import conformal_sets, rc3p_sets

    cal, y, test, _ = data.tabular()
    out = {}
    for a in data.ALPHAS:
        out[f"default/{a}"] = conformal_sets(cal, y, test, a, "rc3p")
        out[f"gap/{a}"] = rc3p_sets(cal, y, test, a, truncated_gap=0.02)
    return out


@case("core", "conformal.multi_cp")
def multi_cp(work, load):
    from clauq import conformal as c

    cal, y, test, _ = data.heads()
    out = {}
    for a in data.ALPHAS:
        out[f"default/{a}"] = c.multi_cp(cal, y, test, a)
        out[f"random/{a}"] = c.multi_cp(cal, y, test, a, method="aps", random_state=6)
        out[f"study/{a}"] = c.multi_cp(
            cal,
            y,
            test,
            a,
            decimals=4,
            holdout=0.05,
            method="raps",
            penalty=0.05,
            k_reg=3,
            penalty_offset=True,
            random_state=7,
        )
    return out


@case("core", "conformal.SplitConformalClassifier")
def split_classifier(work, load):
    from sklearn.linear_model import LogisticRegression

    from clauq.conformal import SplitConformalClassifier

    x, y, xt, _ = data.classification()
    out = {}
    for m in ("lac", "aps", "raps", "saps"):
        for cc in (False, True):
            model = SplitConformalClassifier(
                LogisticRegression(), method=m, random_state=8, class_conditional=cc
            ).fit(x, y)
            for a in data.ALPHAS:
                out[f"{m}/{cc}/{a}"] = model.predict_set(xt, alpha=a)
    out["classes"] = model.classes_
    out["predict"] = model.predict(xt)
    out["predict_proba"] = model.predict_proba(xt)
    model.fit(x[:200], y[:200], calibration=(x[200:], y[200:]))
    out["explicit"] = model.predict_set(xt)
    (work / "classifier.pkl").write_bytes(pickle.dumps(model))
    # A file from the 0.2.0 run of this same job.
    saved = pickle.loads((load / "classifier.pkl").read_bytes())
    out["pickled"] = saved.predict_set(xt)
    return out


@case(
    "core",
    "ensemble.ensemble_report",
    "ensemble.credal_sets",
    "ensemble.flip_rate",
    "ensemble.credit_targets",
    "ensemble.credit_uncertainty",
)
def ensemble(work, load):
    from clauq import ensemble as e

    d = data.draws()
    t = e.credit_targets(d)
    return {
        "report": e.ensemble_report(d),
        "credal": e.credal_sets(d.min(0), d.max(0)),
        "flip": e.flip_rate(d),
        "flip_threshold": e.flip_rate(d, 0.3),
        "targets": t,
        "credit": e.credit_uncertainty(**t),
    }


@case(
    "core",
    "metrics.set_report",
    "metrics.classification_report",
    "benchmark.compare",
)
def metrics(work, load):
    from clauq.benchmark import compare
    from clauq.metrics import classification_report, set_report

    cal, y, test, yt = data.tabular()
    return {
        "sets": set_report(yt, test > 0.2, alpha=0.2),
        "names": set_report(
            np.array(list("abcde"))[yt], test > 0.2, classes=list("abcde")
        ),
        "classification": classification_report(yt, test),
        "bins": classification_report(yt, test, 7),
        "compare": {a: compare(cal, y, test, yt, a) for a in data.ALPHAS},
    }


@case("core", "pipeline.main")
def clauq_run(work, load):
    cal, y, test, yt = data.tabular()
    path = work / "run.npz"
    np.savez(path, cal=cal, y_cal=y, test=test, y_test=yt)
    out = {"default": command("clauq.pipeline", [path])}
    for m in ("all", "rc3p", "lac", "aps", "raps", "saps"):
        out[m] = command("clauq.pipeline", [path, "--method", m, "--alpha", "0.05"])
    return out


@case(
    "core",
    "spatial.spatial_scores",
    "spatial.spatial_split",
    "spatial.smooth_probabilities",
    "spatial.sacp_scores",
    "spatial.predict_scene",
)
def spatial(work, load):
    from clauq import spatial as s

    p, y, _, _ = data.scene()
    out = {
        f"scores_{m}": s.spatial_scores(p, 5, 0.4, m)
        for m in ("lac", "aps", "raps", "saps")
    }
    out["sacp"] = s.sacp_scores(p, 5, 0.4, seed=9, iterations=2)
    out["smooth"] = s.smooth_probabilities(p, 5, 0.4, 2)
    out["smooth_heads"] = s.smooth_probabilities(np.stack([p, p[::-1]]))
    out["split"] = s.spatial_split(np.pad(y, 30, mode="wrap"), block=8, patch=5)
    out["predict"] = s.predict_scene(
        lambda b: b.mean((1, 2)) / b.mean((1, 2)).sum(-1, keepdims=True),
        p,
        patch_size=5,
        batch_size=100,
    )
    return out


@case("core", "scene.evaluate_scene", "scene.main")
def scene(work, load):
    from clauq.scene import evaluate_scene

    p, y, cal, test = data.scene()
    out = {}
    for m in ("lac", "aps", "raps", "saps", "sacp"):
        for cc in (False, True):
            for a in data.ALPHAS:
                out[f"{m}/{cc}/{a}"] = evaluate_scene(
                    p,
                    y,
                    cal,
                    test,
                    method=m,
                    alpha=a,
                    window=5,
                    tile_rows=11,
                    seed=9,
                    class_conditional=cc,
                )
    path = work / "scene.npz"
    np.savez(path, probabilities=p, labels=y, calibration=cal, evaluation=test)
    for m in ("aps", "sacp"):
        folder = work / f"scene_{m}"
        out[f"command_{m}"] = command("clauq.scene", [path, folder, "--method", m])
        with np.load(folder / "maps.npz") as maps:
            out[f"maps_{m}"] = dict(maps)
    return out


# --- TensorFlow -----------------------------------------------------------------------

BACKBONES = ("AlexNet", "GFNet", "ViT")


def reset(seed=0):
    from tensorflow import keras

    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)


@case(
    "models",
    "models.PatchExtractor",
    "models.PatchPositionEncoder",
    "models.PatchEncoderWithCLS",
    "models.GlobalFilterLayer",
    "models.gf_block",
    "models.transformer_block",
    "models.build_alexnet",
    "models.build_gfnet",
    "models.build_vit_unet_singlehead",
    "models.build_model",
    "models.ALEXNET_CFG",
)
def models(work, load):
    from tensorflow import keras

    from clauq.models import ALEXNET_CFG, build_model

    x, _, _ = data.patches()
    out = {"config": ALEXNET_CFG}
    for name in BACKBONES:
        reset()
        model = build_model(name, x.shape[1:], 3)
        out[name] = model.predict(x, verbose=0)
        model.save(work / f"{name}.keras")
        saved = load / f"{name}.keras"
        out[f"{name}_weights"] = build_model(
            name, x.shape[1:], 3, weights=saved
        ).predict(x, verbose=0)
        out[f"{name}_file"] = keras.models.load_model(saved).predict(x, verbose=0)
    return out


@case(
    "training",
    "training.seed_everything",
    "training.compile_study",
    "training.train_backbone",
    "training.train_ensemble",
    "training.member_probabilities",
    "training.credit_student",
    "training.train_credit",
    "training.credit_predict",
    "training.BATCH_SIZE",
    "training.EPOCHS",
    "training.LEARNING_RATE",
    "training.ALEXNET_LR",
    "training.CREDIT_LEARNING_RATE",
)
def training(work, load):
    from clauq import training as t
    from clauq.ensemble import credit_targets

    x, y, _ = data.patches()
    val = (x[:12], y[:12])
    out = {
        k: getattr(t, k)
        for k in (
            "BATCH_SIZE",
            "EPOCHS",
            "LEARNING_RATE",
            "ALEXNET_LR",
            "CREDIT_LEARNING_RATE",
        )
    }
    for name in BACKBONES:
        model = t.train_backbone(name, x, y, val, 3, epochs=2, batch_size=16)
        out[f"backbone_{name}"] = model.predict(x, verbose=0)
        out[f"history_{name}"] = model.history_
    members = t.train_ensemble("GFNet", x, y, val, 3, members=2, epochs=1)
    draws = t.member_probabilities(members, x)
    out["members"] = draws
    student = t.train_credit(
        "GFNet",
        x,
        credit_targets(draws),
        (x[:12], credit_targets(draws[:, :12])),
        3,
        epochs=2,
        batch_size=16,
    )
    out["credit"] = t.credit_predict(student, x)
    return out


@case(
    "multihead",
    "multihead.build_multihead",
    "multihead.load_multihead",
    "multihead.head_probabilities",
    "multihead.train_multihead",
    "multihead.HEADS",
    "multihead.BATCH_SIZE",
    "multihead.EPOCHS",
    "multihead.CUSTOM_OBJECTS",
    "multihead.GF_MLP",
    "multihead.GF_DropPath",
    "multihead.GF_Expand_Dims",
    "multihead.GF_Patches",
    "multihead.GF_PatchEncoder",
    "multihead.GF_GlobalFilter",
    "multihead.GF_Block",
    "multihead.ViT_Patches",
    "multihead.ViT_PatchEncoder",
    "multihead.ViT_Weighted_add",
    "multihead.ViT_TransFormer",
    "multihead.ViT_TransFormer_Block",
    "multihead.ViT_Class_Token_Norm",
)
def multihead(work, load):
    from clauq import multihead as m

    x, y, _ = data.patches()
    out = {
        "HEADS": m.HEADS,
        "BATCH_SIZE": m.BATCH_SIZE,
        "EPOCHS": m.EPOCHS,
        "CUSTOM_OBJECTS": sorted(m.CUSTOM_OBJECTS),
    }
    for name in BACKBONES:
        reset()
        model = m.build_multihead(name, x.shape[1:], 3, heads=2)
        out[name] = m.head_probabilities(model, x)
        model.save(work / f"{name}_heads.keras")
        saved = m.load_multihead(load / f"{name}_heads.keras")
        out[f"{name}_file"] = m.head_probabilities(saved, x)
    model = m.train_multihead(
        "AlexNet", x, y, (x[:12], y[:12]), 3, heads=2, epochs=2, batch_size=16
    )
    out["trained"] = m.head_probabilities(model, x)
    return out


@case(
    "dapm",
    "dapm.DAPM",
    "dapm.Sampling",
    "dapm.GradientReversal",
    "dapm.build_encoder",
    "dapm.build_decoder",
    "dapm.build_classifier",
    "dapm.build_discriminator",
    "dapm.build_diffusion",
    "dapm.beta_schedule",
    "dapm.feature_extractor",
    "dapm.PARTS",
    "dapm.DEFAULTS",
    "dapm.WEIGHTS",
    "dapm.TARGET_DIFFUSION_WEIGHT",
)
def dapm(work, load):
    from clauq import dapm as d
    from clauq.models import build_model

    x, y, target = data.patches()
    reset()
    backbone = build_model("GFNet", x.shape[1:], 3, num_blocks=1, hidden_dim=8)
    model = d.DAPM(backbone, 3, **data.DAPM_SETTINGS).fit(
        x,
        y,
        target,
        validation=(x[:12], y[:12]),
        target_validation=target[:12],
        stage1_epochs=2,
        stage2_epochs=2,
        batch_size=16,
        verbose=False,
    )
    backbone.save_weights(work / "dapm_backbone.weights.h5")
    model.save(work, "toy")
    backbone.load_weights(load / "dapm_backbone.weights.h5")
    saved = d.DAPM.load(backbone, load, "toy")
    return {
        "history": model.history_,
        "transform": model.transform(x),
        "predict_proba": model.predict_proba(x),
        "sample": model.sample(x, 4, seed=1),
        "loaded_proba": saved.predict_proba(x),
        "loaded_sample": saved.sample(x, 4, seed=1),
        "PARTS": d.PARTS,
        "DEFAULTS": d.DEFAULTS,
        "WEIGHTS": d.WEIGHTS,
        "TARGET_DIFFUSION_WEIGHT": d.TARGET_DIFFUSION_WEIGHT,
        "beta_schedule": d.beta_schedule(7),
    }


def public_names(group):
    """List the classes, functions and constants that the clauq modules define."""
    names = []
    for module in MODULES[group]:
        m = importlib.import_module(f"clauq.{module}")
        for name, value in vars(m).items():
            defined = getattr(value, "__module__", "") == m.__name__
            if not name.startswith("_") and (defined or name.isupper()):
                names.append(f"{module}.{name}")
    return sorted(names)


def reachable(group):
    """List every public clauq name that can be imported from each module."""
    names = []
    for module in MODULES[group]:
        m = importlib.import_module(f"clauq.{module}")
        for name, value in vars(m).items():
            ours = str(getattr(value, "__module__", "")).startswith("clauq")
            if not name.startswith("_") and (ours or name.isupper()):
                names.append(f"{module}.{name}")
    return sorted(names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=list(CASES))
    parser.add_argument("output", type=Path)
    parser.add_argument("version", help="clauq version that must be running")
    parser.add_argument("--load-from", type=Path, help="folder of the 0.2.0 run")
    args = parser.parse_args()
    import clauq

    print("clauq", clauq.__version__, "from", clauq.__file__)
    if clauq.__version__ != args.version:
        sys.exit(f"Expected clauq {args.version}")
    if args.group != "core":
        import tensorflow as tf

        tf.config.experimental.enable_op_determinism()
    args.output.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for name, fn in CASES[args.group].items():
        values = flat(fn(args.output, args.load_from or args.output))
        arrays.update({f"{name}/{k}": v for k, v in values.items()})
        print(f"{name}: {len(values)} arrays", flush=True)
    np.savez(args.output / f"{args.group}.npz", **arrays)
    (args.output / f"{args.group}.json").write_text(
        json.dumps(
            {
                "version": clauq.__version__,
                "defined": public_names(args.group),
                "reachable": reachable(args.group),
                "covers": COVERS[args.group],
            }
        )
    )


if __name__ == "__main__":
    main()

"""Run every method on every model of a run and fill the tables."""

from __future__ import annotations

import time
import traceback

import numpy as np

from .._base import get_method
from .._optional import require
from .._version import __version__
from ..metrics import classification_report, set_report
from ..spatial import smooth_probabilities
from .comparison import _count, _summary
from .config import MODELS, slug
from .store import StepMismatch, logger

KEYS = ("network", "model", "method")


def evaluate(trainer) -> dict:
    """Return the tables of :class:`PipelineResult` by name."""
    config, split = trainer.config, trainer.split
    names = trainer.data.class_names
    y = split.y("test")
    tables = {t: [] for t in ("metrics", "accuracy", "class_coverage", "confusion")}
    tables["uncertainty"] = []
    for network in config.names():
        for model in config.models_of(network):
            try:
                outputs, sha = trainer.outputs(network, model)
            except (ImportError, StepMismatch):
                raise
            except Exception as e:  # noqa: BLE001 - shown in the table
                outputs, sha = _error(e), None
            else:
                for label, p in _predictions(model, outputs):
                    row = {"network": network, "model": label}
                    tables["accuracy"].append(row | _accuracy(y, p[split.test]))
                    if label == model:
                        matrix = _confusion(y, p[split.test], names)
                        tables["confusion"] += [row | r for r in matrix]
            for label, spec in config.method_specs().items():
                kind = get_method(spec["method"], **spec["params"]).input
                if kind not in MODELS[model] or model not in (spec["models"] or MODELS):
                    continue
                keys = dict(zip(KEYS, (network, model, label)))
                start = time.time()
                try:
                    if sha is None:
                        row = dict(outputs)
                    else:
                        row = _evaluate_method(
                            trainer, keys, spec, outputs[kind], sha, tables
                        )
                except Exception as e:  # noqa: BLE001 - shown in the table
                    row = _error(e)
                row["seconds"] = round(time.time() - start, 1)
                tables["metrics"].append(keys | row)
                logger.info("%s | %s | %s | %s", *keys.values(), row["status"])
    frame = require("pandas").DataFrame
    out = {name: frame(rows) for name, rows in tables.items()}
    last = [c for c in ("status", "seconds", "traceback") if c in out["metrics"]]
    first = [c for c in out["metrics"] if c not in last]
    out["metrics"] = out["metrics"][first + last]
    # Whole numbers stay whole numbers next to the empty cells of other methods.
    for column in first:
        if column.removeprefix("scene_") in ("one", "several", "none"):
            out["metrics"][column] = out["metrics"][column].astype("Int64")
    return out


def method_folder(network, model, method):
    """Return the name of the saved step of one method."""
    return f"{slug(network)}/{model}_methods/{slug(method)}"


def _error(e):
    return {
        "status": f"error: {type(e).__name__}: {e}",
        "traceback": traceback.format_exc(limit=3),
    }


def _predictions(model, outputs):
    """Yield the class probabilities whose accuracy is reported."""
    if model == "ensemble":
        yield model, outputs["draws"].mean(0)
        for i, p in enumerate(outputs["draws"]):
            yield f"ensemble member {i + 1}", p
    elif model == "multihead":
        yield model, outputs["heads"].mean(0)
    elif model == "credit":
        yield model, outputs["credit"]["p_star"]
    else:
        yield model, outputs["probabilities"]


def _accuracy(y, p):
    from sklearn.metrics import cohen_kappa_score, f1_score

    top, report = p.argmax(1), classification_report(y, p)
    return {
        "accuracy": report["accuracy"],
        "kappa": float(cohen_kappa_score(y, top)),
        "macro_f1": float(f1_score(y, top, average="macro")),
        **{k: report[k] for k in ("nll", "brier", "ece")},
    }


def _confusion(y, p, names):
    from sklearn.metrics import confusion_matrix

    matrix = confusion_matrix(y, p.argmax(1), labels=np.arange(len(names)))
    for name, row in zip(names, matrix):
        predicted = {f"predicted {n}": int(v) for n, v in zip(names, row)}
        yield {"true_class": name, **predicted}


def _apply(split, spec, kind, x, alpha):
    """Calibrate one method and return its result for every sample."""
    method = get_method(spec["method"], **spec["params"])
    cal, y, shape = split.calibration, split.y("calibration"), split.labels.shape
    if spec["smooth"] is not None:
        cube = x.reshape(*x.shape[:-2], *shape, x.shape[-1])
        x = smooth_probabilities(cube, spec["smooth"]).reshape(x.shape)
    if kind == "scene":
        x = x.reshape(*shape, -1)
        # The method sees the labels of the calibration pixels only.
        known = np.zeros(split.labels.size, np.int64)
        known[cal] = y + 1
        method.fit(x, known.reshape(shape))
    elif kind == "probabilities":
        method.fit(x[cal], y)
    elif kind == "heads":
        method.fit(x[:, cal], y)
    else:
        method.fit(x)
    r = method.predict_result(x, alpha)
    n = split.labels.size
    out = {"prediction": r.probabilities.reshape(n, -1).argmax(1).astype(np.int16)}
    if r.sets is not None:
        out["sets"] = r.sets.reshape(n, -1)
    skip = ("set_size", "uncertain") if r.sets is not None else ()
    for name, value in r.uncertainty.items():
        if name not in skip:
            out[f"measure_{name}"] = value.reshape(n)
    return out


def _evaluate_method(trainer, keys, spec, x, sha, tables):
    split, config = trainer.split, trainer.config
    kind = get_method(spec["method"], **spec["params"]).input
    made_from = {
        "method": spec["method"],
        "params": spec["params"],
        "smooth": spec["smooth"],
        "alpha": config.alpha,
        "split": split.checksum,
        "probabilities": sha,
        "clauq": __version__,
    }
    # Methods take minutes at most, so one with other settings is simply run again.
    arrays = trainer.store.step(
        method_folder(*keys.values()),
        made_from,
        lambda folder: _apply(split, spec, kind, x, config.alpha),
        replace=True,
    ).load()
    y, test, names = split.y("test"), split.test, trainer.data.class_names
    right = arrays["prediction"][test] == y
    row = {"accuracy": float(right.mean())}
    if "sets" in arrays:
        sets = arrays["sets"]
        report = set_report(y, sets[test], alpha=config.alpha)
        row |= _summary(report) | _count(sets[test])
        row["lowest_class"] = names[row["lowest_class"]]
        if trainer.data.is_image:
            row |= _count(sets, "scene_")
        coverage = dict(zip(names, report["class_coverage"]))
        tables["class_coverage"].append(keys | coverage)
    for name, value in arrays.items():
        if name.startswith("measure_"):
            v = value[test].astype(float)
            tables["uncertainty"].append(
                keys
                | {
                    "measure": name.removeprefix("measure_"),
                    "mean_test": float(v.mean()),
                    "mean_right": float(v[right].mean()) if right.any() else None,
                    "mean_wrong": float(v[~right].mean()) if not right.all() else None,
                    "mean_all_samples": float(value.mean()),
                }
            )
    return row | {"status": "ok"}

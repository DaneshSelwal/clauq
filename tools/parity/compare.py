"""Compare the results of clauq 0.2.0 with those of the new code, value by value.

    python tools/parity/compare.py core OLD_DIR NEW_DIR

It checks that

1. every array computed through the 0.2.0 functions is identical in both versions;
2. every registered method class gives the arrays of its 0.2.0 function;
3. every name that could be imported in 0.2.0 still can.

It prints a Markdown report that also lists what has no comparison, such as methods added
after 0.2.0. Any difference or lost name makes it exit with an error.
"""

import importlib
import json
import sys
import warnings
from pathlib import Path

import data
import numpy as np

from clauq import available_methods, get_method


def lac():
    cal, y, test, _ = data.tabular()
    m = get_method("lac").fit(cal, y)
    return {f"split/lac/{a}": m.predict_set(test, a) for a in data.ALPHAS}


def ranked(name, options, key):
    def run():
        cal, y, test, _ = data.tabular()
        plain = get_method(name).fit(cal, y)
        random = get_method(name, random_state=3).fit(cal, y)
        out = {}
        for a in data.ALPHAS:
            out[f"split/{name}/{a}"] = plain.predict_set(test, a)
            out[f"split/{name}_random/{a}"] = random.predict_set(test, a)
            if options:
                m = get_method(name, **options).fit(cal, y)
                out[f"split/{key}/{a}"] = m.predict_set(test, a)
        return out

    return run


def class_conditional():
    cal, y, test, _ = data.tabular()
    return {
        f"class_conditional/{s}/{a}": get_method("class_conditional", score=s)
        .fit(cal, y)
        .predict_set(test, a)
        for a in data.ALPHAS
        for s in ("lac", "aps")
    }


def clustered():
    cal, y, test, _ = data.tabular()
    plain = get_method("clustered").fit(cal, y)
    features = get_method("clustered", clusters=3, random_state=5).fit(
        cal, y, features=cal[:, :2] ** 2
    )
    out = {}
    for a in data.ALPHAS:
        out[f"clustered/default/{a}"] = plain.predict_set(test, a)
        out[f"clustered/features/{a}"] = features.predict_set(test, a)
    return out


def rc3p():
    cal, y, test, _ = data.tabular()
    plain = get_method("rc3p").fit(cal, y)
    gap = get_method("rc3p", truncated_gap=0.02).fit(cal, y)
    out = {}
    for a in data.ALPHAS:
        out[f"rc3p/default/{a}"] = plain.predict_set(test, a)
        out[f"rc3p/gap/{a}"] = gap.predict_set(test, a)
    return out


def multi_cp():
    cal, y, test, _ = data.heads()
    models = {
        "default": get_method("multi_cp"),
        "random": get_method("multi_cp", score="aps", random_state=6),
        "study": get_method(
            "multi_cp",
            score="raps",
            score_params={"penalty": 0.05, "k_reg": 3, "penalty_offset": True},
            decimals=4,
            holdout=0.05,
            random_state=7,
        ),
    }
    return {
        f"multi_cp/{k}/{a}": m.fit(cal, y).predict_set(test, a)
        for k, m in models.items()
        for a in data.ALPHAS
    }


def split_classifier():
    from sklearn.linear_model import LogisticRegression

    x, y, xt, _ = data.classification()
    out = {}
    for s in ("lac", "aps", "raps", "saps"):
        for cc in (False, True):
            m = get_method(
                "split_classifier",
                estimator=LogisticRegression(),
                method=s,
                random_state=8,
                class_conditional=cc,
            ).fit(x, y)
            for a in data.ALPHAS:
                r = m.predict_result(xt, a)
                out[f"split_classifier/{s}/{cc}/{a}"] = r.sets
    out["split_classifier/predict"] = r.prediction
    out["split_classifier/predict_proba"] = r.probabilities
    return out


def ensemble():
    d = data.draws()
    r = get_method("ensemble").fit(d).predict_result(d)
    return {
        "ensemble/report/mean": r.probabilities,
        "ensemble/report/sets": r.sets,
        "ensemble/report/lower": r.bounds[0],
        "ensemble/report/upper": r.bounds[1],
        **{f"ensemble/report/{k}": v for k, v in r.uncertainty.items()},
    }


def flip_rate():
    d = data.draws()
    out = {}
    for key, options in (("flip", {}), ("flip_threshold", {"threshold": 0.3})):
        r = get_method("flip_rate", **options).fit(d).predict_result(d)
        out[f"ensemble/{key}/prediction"] = r.prediction
        out.update({f"ensemble/{key}/{k}": v for k, v in r.uncertainty.items()})
    return out


def credit():
    from clauq.ensemble import credit_targets

    t = credit_targets(data.draws())
    r = get_method("credit").fit(t).predict_result(t)
    return {
        "ensemble/targets/p_star": r.probabilities,
        "ensemble/credit/sets": r.sets,
        "ensemble/credit/lower": r.bounds[0],
        "ensemble/credit/upper": r.bounds[1],
        **{f"ensemble/credit/{k}": v for k, v in r.uncertainty.items()},
    }


def scene(name, scores, **options):
    def run():
        p, y, cal, _ = data.scene()
        out = {}
        for s in scores:
            extra = {} if s == "sacp" else {"score": s}
            for cc in (False, True):
                m = get_method(
                    name, window=5, class_conditional=cc, **options, **extra
                ).fit(p, np.where(cal, y, 0))
                for a in data.ALPHAS:
                    r = m.predict_result(p, a)
                    key = f"scene/{s}/{cc}/{a}/0"
                    out[f"{key}/prediction"] = r.prediction
                    out[f"{key}/sets"] = r.sets
                    out[f"{key}/set_size"] = r.uncertainty["set_size"]
                    out[f"{key}/uncertain"] = r.uncertainty["uncertain"]
        return out

    return run


def dapm(old):
    def run():
        from clauq.models import build_model
        from clauq.models.dapm import DAPM

        x, _, _ = data.patches()
        backbone = build_model("GFNet", x.shape[1:], 3, num_blocks=1, hidden_dim=8)
        backbone.load_weights(old / "dapm_backbone.weights.h5")
        model = DAPM.load(backbone, old, "toy")
        r = model.predict_result(x, n_samples=4, seed=1)
        return {
            "dapm/loaded_proba": r.probabilities,
            "dapm/loaded_sample": model.sample(x, 4, seed=1),
        }

    return run


def method_checks(group, old):
    if group == "tensorflow":
        return {"dapm": dapm(old)}
    return {
        "lac": lac,
        "aps": ranked("aps", None, None),
        "raps": ranked(
            "raps", {"penalty": 0.05, "k_reg": 2, "random_state": 4}, "raps_options"
        ),
        "saps": ranked("saps", {"weight": 0.3}, "saps_options"),
        "class_conditional": class_conditional,
        "clustered": clustered,
        "rc3p": rc3p,
        "multi_cp": multi_cp,
        "split_classifier": split_classifier,
        "ensemble": ensemble,
        "flip_rate": flip_rate,
        "credit": credit,
        "smoothed": scene("smoothed", ("lac", "aps", "raps", "saps"), tile_rows=11),
        "sacp": scene("sacp", ("sacp",), seed=9),
    }


def difference(a, b):
    """Return an empty string for identical arrays, else what differs."""
    if a.shape != b.shape:
        return f"shape {a.shape} became {b.shape}"
    numeric = a.dtype.kind in "fiub" and b.dtype.kind in "fiub"
    if np.array_equal(a, b, equal_nan=numeric):
        return ""
    if not numeric:
        return "values differ"
    gap = np.abs(a.astype(float) - b.astype(float))
    return f"{int((gap > 0).sum())} of {a.size} values differ, at most {gap.max():.3g}"


def main():
    group, old_dir, new_dir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    if group == "tensorflow":
        importlib.import_module("clauq.models.dapm")
    old, new = (dict(np.load(d / f"{group}.npz")) for d in (old_dir, new_dir))
    was, now = (
        json.loads((d / f"{group}.json").read_text()) for d in (old_dir, new_dir)
    )
    failures = []
    print(f"## {group}: clauq {was['version']} against {now['version']}\n")
    if set(old) != set(new):
        failures.append(f"different result names: {sorted(set(old) ^ set(new))}")
    print("| 0.2.0 functions | arrays | identical |\n|---|---:|---:|")
    for name in was["covers"]:
        keys = [k for k in old if k.startswith(f"{name}/") and k in new]
        bad = {k: d for k in keys if (d := difference(old[k], new[k]))}
        print(f"| {name} | {len(keys)} | {len(keys) - len(bad)} |")
        failures += [f"{k}: {d}" for k, d in bad.items()]

    print("\n| Method class | arrays | identical to 0.2.0 |\n|---|---:|---:|")
    checks = method_checks(group, old_dir)
    for name, run in checks.items():
        arrays = run()
        bad = {
            k: d for k, v in arrays.items() if (d := difference(old[k], np.asarray(v)))
        }
        print(f"| {name} | {len(arrays)} | {len(arrays) - len(bad)} |")
        failures += [f"method {name}, {k}: {d}" for k, d in bad.items()]

    print("\nNot covered by this comparison:\n")
    covered = {c for names in was["covers"].values() for c in names}
    missing = [f"`{n}`" for n in was["defined"] if n not in covered]
    print("* 0.2.0 names:", ", ".join(missing) or "none")
    listed = set(available_methods()) - set(checks)
    if group == "tensorflow":
        listed &= set(available_methods("patches"))
    for name in sorted(listed):
        print(f"* method `{name}`: no 0.2.0 result to compare with")
    if not listed:
        print("* methods: none")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        lost = []
        for path in was["reachable"]:
            module, name = path.rsplit(".", 1)
            if not hasattr(importlib.import_module(f"clauq.{module}"), name):
                lost.append(path)
    print(
        f"\nImport paths of 0.2.0 that still work: "
        f"{len(was['reachable']) - len(lost)} of {len(was['reachable'])}"
    )
    failures += [f"cannot import {p}" for p in lost]
    print("\nResult:", "**different**" if failures else "**identical**\n")
    for f in failures:
        print("*", f)
    sys.exit(bool(failures))


if __name__ == "__main__":
    main()

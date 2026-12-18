"""Measure split sensitivity on the bundled digits dataset, with no downloads."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from clauq.benchmark import compare


def run(seed):
    x, y = load_digits(return_X_y=True)
    train, held = train_test_split(np.arange(len(y)), test_size=0.4, random_state=seed)
    cal, test = np.array_split(held, 2)
    model = RandomForestClassifier(n_estimators=100, random_state=seed).fit(
        x[train], y[train]
    )
    p, q = model.predict_proba(x[cal]), model.predict_proba(x[test])
    return {
        "seed": seed,
        "counts": dict(
            zip(
                ("train", "calibration", "evaluation"),
                map(len, (train, cal, test)),
                strict=True,
            )
        ),
        "results": compare(p, y[cal], q, y[test], alpha=0.05),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("digits.json"))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    runs = [run(seed) for seed in range(args.seed, args.seed + args.repeats)]
    report = {
        "dataset": "sklearn digits",
        "versions": {
            p: version(p) for p in ("clauq", "scikit-learn", "numpy", "scipy")
        },
        "runs": runs,
    }
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(f"### Digits, {len(runs)} splits starting at seed {args.seed}, target 95%\n")
    print("| Method | Mean coverage | Coverage SD | Mean set size | Empty sets |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for name in runs[0]["results"]["methods"]:
        rows = [r["results"]["methods"][name] for r in runs]
        coverage = [r["coverage"] for r in rows]
        sd = f"{np.std(coverage, ddof=1):.2%}" if len(rows) > 1 else "n/a"
        size = np.mean([r["mean_size"] for r in rows])
        empty = np.mean([r["empty_rate"] for r in rows])
        print(f"| {name} | {np.mean(coverage):.2%} | {sd} | {size:.3f} | {empty:.2%} |")


if __name__ == "__main__":
    main()

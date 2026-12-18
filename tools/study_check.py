"""Compare a replay against the original published tables and vary APS randomization."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from replay_scene import evaluate

from clauq.scene import evaluate_scene
from clauq.spatial import spatial_split

TABLES = Path(__file__).resolve().parents[1] / "docs/results"


def check(dataset, model, path, seed):
    with np.load(path, allow_pickle=False) as cache:
        p, y = cache["probabilities"], cache["labels"]
    report = evaluate(p, y)

    def rows(name):
        with (TABLES / name).open() as f:
            for r in csv.DictReader(f):
                if r["dataset"] == dataset and r["model"] == model:
                    key = r["method"] if r["window"] == "0" else "SACP_" + r["window"]
                    yield key, r

    deltas = []
    for key, r in rows("comparison.csv"):
        if int(r["support"]) != report["evaluation"]:
            raise ValueError("Evaluation size differs from study")
        for metric in ("coverage", "mean_size", "singleton_rate", "empty_rate"):
            deltas.append(
                abs(report["methods"][key][metric] - float(r["published_" + metric]))
            )
    class_deltas = []
    for key, r in rows("classwise.csv"):
        i = int(r["class_id"])
        if int(r["support"]) != report["support"][i]:
            raise ValueError("Class support mismatch")
        class_deltas.append(
            abs(report["methods"][key]["class_coverage"][i] - float(r["published"]))
        )
    if len(deltas) != 28 or len(class_deltas) != 7 * p.shape[-1]:
        raise ValueError("Incomplete reference rows")
    report.update(
        dataset=dataset,
        model=model,
        max_metric_difference=max(deltas),
        max_class_difference=max(class_deltas),
    )
    masks = spatial_split(y)
    report["sensitivity"] = []
    for conditional in [False, True]:
        _, alternative = evaluate_scene(
            p,
            y,
            masks["calibration"],
            masks["evaluation"],
            method="sacp",
            seed=seed,
            class_conditional=conditional,
        )
        report["sensitivity"].append(alternative)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["dias", "6_band"])
    parser.add_argument("model", choices=["AlexNet", "GFNet", "ViT"])
    parser.add_argument("cache", type=Path)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.dataset, args.model, args.cache, args.seed)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"### {args.dataset} {args.model}")
    print(
        "Maximum absolute differences across overall metrics and class coverage",
        result["max_metric_difference"],
        result["max_class_difference"],
    )
    print(f"\nSACP 3×3 sensitivity at seed {args.seed}\n")
    print("| Calibration | Coverage | Lowest class coverage | Mean size |")
    print("|---|---:|---:|---:|")
    for entry in result["sensitivity"]:
        v = entry["prediction_sets"]
        print(
            f"| {'Per class' if entry['class_conditional'] else 'Shared'} | {v['coverage']:.2%} | {min(v['class_coverage']):.2%} | {v['mean_size']:.3f} |"
        )
    if max(result["max_metric_difference"], result["max_class_difference"]) > 1e-12:
        raise SystemExit(
            "Published metrics differ. Inspect the JSON before drawing conclusions."
        )

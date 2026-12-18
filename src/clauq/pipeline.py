"""Batch evaluation for saved classifier probabilities."""

import argparse
import json

import numpy as np

from ._version import __version__
from .conformal import conformal_sets
from .metrics import classification_report, set_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"clauq {__version__}")
    parser.add_argument("file", help="NPZ with cal, y_cal, test, y_test")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument(
        "--method", choices=["all", "rc3p", "lac", "aps", "raps", "saps"], default="lac"
    )
    args = parser.parse_args()
    with np.load(args.file, allow_pickle=False) as data:
        p, y = data["test"], data["y_test"]
        if args.method == "all":
            from .benchmark import compare

            print(
                json.dumps(
                    compare(data["cal"], data["y_cal"], p, y, args.alpha), indent=2
                )
            )
            return
        sets = conformal_sets(data["cal"], data["y_cal"], p, args.alpha, args.method)
        print(
            json.dumps(
                {
                    **classification_report(y, p),
                    **set_report(y, sets, alpha=args.alpha),
                },
                indent=2,
            )
        )

"""Batch evaluation for saved classifier probabilities."""

import argparse
import json

from .._version import __version__
from .config import RunConfig, run_methods
from .runner import run_pipeline


def _parameter(text):
    name, sep, value = text.partition("=")
    if not sep or not name:
        raise argparse.ArgumentTypeError("use NAME=VALUE")
    try:
        return name, json.loads(value)
    except json.JSONDecodeError:
        return name, value


def main(argv=None):
    """Run ``clauq-run`` and print the report as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"clauq {__version__}")
    parser.add_argument(
        "file", nargs="?", help="NPZ with cal, y_cal, test, y_test (or set in --config)"
    )
    # No defaults here: RunConfig holds them, and --config must not be overridden.
    parser.add_argument("--alpha", type=float, help="target miscoverage (default 0.1)")
    parser.add_argument(
        "--method", choices=["all", *run_methods()], help="default: lac"
    )
    parser.add_argument(
        "--param",
        action="append",
        type=_parameter,
        metavar="NAME=VALUE",
        help="constructor argument of the method; repeat for more",
    )
    parser.add_argument("--bins", type=int, help="calibration error bins (default 15)")
    parser.add_argument("--output", help="also write the report to this JSON file")
    parser.add_argument(
        "--config", help="JSON file with these settings; options given here win"
    )
    args = vars(parser.parse_args(argv))
    path = args.pop("config")
    params = args.pop("param")
    settings = {k: v for k, v in args.items() if v is not None}
    if params:
        settings["params"] = dict(params)
    if path is None and "file" not in settings:
        parser.error("the following arguments are required: file")
    try:
        config = (
            RunConfig(**settings)
            if path is None
            else RunConfig.from_file(path, **settings)
        )
    except (OSError, ValueError) as e:
        parser.error(str(e))
    print(json.dumps(run_pipeline(config), indent=2))

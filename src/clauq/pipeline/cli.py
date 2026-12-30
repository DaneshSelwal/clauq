"""Run clauq from a settings file, or evaluate saved class probabilities."""

import argparse
import json
import logging
from pathlib import Path

from .._version import __version__
from .config import PipelineConfig, RunConfig, run_methods
from .runner import run_pipeline
from .store import StepMismatch

SETTINGS = (".yaml", ".yml", ".json")
SHOWN = ("network", "model", "method", "accuracy", "coverage", "lowest_class_coverage")
SHOWN += ("mean_set_size", "status")


def _parameter(text):
    name, sep, value = text.partition("=")
    if not sep or not name:
        raise argparse.ArgumentTypeError("use NAME=VALUE")
    try:
        return name, json.loads(value)
    except json.JSONDecodeError:
        return name, value


def main(argv=None):
    """Run ``clauq-run settings.yaml`` or ``clauq-run predictions.npz``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"clauq {__version__}")
    parser.add_argument(
        "file",
        nargs="?",
        help="YAML or JSON settings of a full run, from the data to the Excel file; or "
        "an NPZ with cal, y_cal, test, y_test (or set in --config)",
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
    parser.add_argument(
        "--part",
        action="append",
        help="full run: train only this and stop, for example ViT or ViT/ensemble_2",
    )
    args = vars(parser.parse_args(argv))
    parts = args.pop("part")
    if Path(args["file"] or "").suffix.lower() in SETTINGS:
        file = args.pop("file")
        if any(v is not None for v in args.values()):
            parser.error("a settings file takes only --part; put the rest in the file")
        return _full_run(parser, file, parts)
    if parts:
        parser.error("--part needs a settings file")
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


def _full_run(parser, file, parts):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    try:
        config = PipelineConfig.from_file(file, **({"parts": parts} if parts else {}))
    except (ImportError, OSError, ValueError) as e:
        parser.error(str(e))
    try:
        result = run_pipeline(config)
    except (ImportError, StepMismatch) as e:
        raise SystemExit(f"clauq-run: error: {e}") from e
    if result is not None:
        columns = [c for c in SHOWN if c in result.metrics]
        print(result.metrics[columns].to_string(index=False))
        print(f"\nAll results: {result.output_dir}")

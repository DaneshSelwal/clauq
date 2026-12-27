"""Run a method on saved probabilities."""

import json
from pathlib import Path

import numpy as np

from .._base import get_method
from ..metrics import classification_report, set_report
from .comparison import compare
from .config import RunConfig


def run_pipeline(config: RunConfig) -> dict:
    """Calibrate, predict and evaluate as set in config, and return the report.

    One method gives a flat dict of classification and set metrics. ``method="all"``
    gives the dict of :func:`compare`. The evaluation labels are only used for the
    report.
    """
    with np.load(config.file, allow_pickle=False) as data:
        missing = {"cal", "y_cal", "test", "y_test"} - set(data.files)
        if missing:
            raise ValueError(f"Missing arrays: {sorted(missing)}")
        cal, y_cal, test, y_test = (data[k] for k in ("cal", "y_cal", "test", "y_test"))
    if config.method == "all":
        report = compare(
            cal,
            y_cal,
            test,
            y_test,
            config.alpha,
            methods=config.methods,
            bins=config.bins,
        )
    else:
        method = get_method(config.method, **config.params).fit(cal, y_cal)
        result = method.predict_result(test, config.alpha)
        report = {
            **classification_report(y_test, result.probabilities, config.bins),
            **set_report(y_test, result.sets, alpha=config.alpha),
        }
    if config.output is not None:
        text = json.dumps(report, indent=2)
        Path(config.output).write_text(text + "\n", encoding="utf-8")
    return report

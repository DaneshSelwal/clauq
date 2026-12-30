"""Run a method on saved probabilities, or everything from the data to the Excel file."""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .._base import get_method
from .._optional import require
from .._version import __version__
from ..metrics import classification_report, set_report
from .comparison import compare
from .config import STUDY_NETWORKS, PipelineConfig, RunConfig
from .data import Samples, load_data, scale
from .evaluate import evaluate
from .split import LabelSplit, load_split, split_labels
from .store import Store, logger
from .training import Trainer

if TYPE_CHECKING:
    import pandas as pd


@dataclass
class PipelineResult:
    """The tables of a full run, as pandas data frames.

    Attributes
    ----------
    split
        The split that every network and method used.
    metrics
        One row for each network, model and method. ``status`` is ``ok`` or the error.
    accuracy
        One row for each network and model, and for each ensemble member.
    class_coverage
        Coverage of each class for each network, model and method.
    confusion
        Confusion matrices of the test samples, one below the other.
    uncertainty
        Mean of each uncertainty measure on right and wrong test samples and overall.
    output_dir
        Folder with all files of the run.
    """

    split: LabelSplit
    metrics: pd.DataFrame
    accuracy: pd.DataFrame
    class_coverage: pd.DataFrame
    confusion: pd.DataFrame
    uncertainty: pd.DataFrame
    output_dir: Path


def run_pipeline(
    config: RunConfig | PipelineConfig,
) -> dict[str, Any] | PipelineResult | None:
    """Run what the settings describe.

    With a :class:`PipelineConfig`: load the data, split it once, scale it, train the
    networks, run all methods on the same split, and write tables, maps and the Excel
    file. Finished steps in ``output_dir`` are reused. Returns a
    :class:`PipelineResult`, or None if ``parts`` only trains some networks.

    With a :class:`RunConfig`: calibrate, predict and evaluate on saved probabilities.
    One method gives a flat dict of classification and set metrics. ``method="all"``
    gives the dict of :func:`compare`.

    The test labels are only used for the report.
    """
    if isinstance(config, PipelineConfig):
        return _run_all(config)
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


def _run_all(config):
    # Ask for missing packages now, not after hours of training.
    require("pandas")
    if config.export_excel and not config.parts:
        require("openpyxl")
    if config.export_plots and not config.parts:
        require("matplotlib")
    data = load_data(config)
    if not data.is_image:
        for label, m in config.method_specs().items():
            if m["smooth"] or get_method(m["method"]).input == "scene":
                raise ValueError(f"{label} uses neighbouring pixels: it needs an image")

    folder = Path(config.output_dir)
    store = Store(folder, config.continue_from)
    split = _split(config, data, folder / "split.npz")
    logger.info("split: %s, checksum %s", split.sizes, split.checksum)
    values, low, span = scale(
        data.values,
        split.take(data.values, "train"),
        config.scaling,
        config.percentiles,
    )
    np.savez(folder / "scaling.npz", low=low, span=span)
    trainer = Trainer(config, data, split, Samples(values, config.patch_size), store)
    if any(
        trainer.specs[job.rsplit("/", 1)[0]][0] in STUDY_NETWORKS
        for job in trainer.missing()
    ):
        require("tensorflow")
    _write_settings(config, split, data, folder)
    trainer.train(config.parts)
    if config.parts:
        logger.info("Trained %s. Still missing: %s", config.parts, trainer.missing())
        return None
    result = PipelineResult(split, **evaluate(trainer), output_dir=folder)

    from .export import export

    export(result, config, data, store)
    logger.info("results are in %s", folder)
    return result


def _split(config, data, path):
    if config.split_file is not None:
        split = load_split(config.split_file, data.labels)
        if split.unlabelled != data.unlabelled:
            raise ValueError(f"{config.split_file} leaves out other samples")
    else:
        split = split_labels(
            data.labels,
            sizes=config.sizes,
            seed=config.seed,
            unlabelled=data.unlabelled,
        )
    if path.exists():
        load_split(path, data.labels, checksum=split.checksum)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        split.save(path)
    return split


def versions() -> dict[str, str]:
    """Return the versions of Python, clauq and the packages a run uses."""
    out = {"python": platform.python_version(), "clauq": __version__}
    for name in ("numpy", "scipy", "scikit-learn", "pandas", "tensorflow", "keras"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "not installed"
    return out


def _write_settings(config, split, data, folder):
    content = {
        "settings": config.to_dict(),
        "split": {"checksum": split.checksum, **split.sizes},
        "classes": data.class_names,
        "versions": versions(),
    }
    text = json.dumps(content, indent=2, ensure_ascii=False)
    (folder / "config.json").write_text(text + "\n", encoding="utf-8")

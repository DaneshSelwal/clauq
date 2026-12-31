"""Settings of a run: on saved probabilities, or from the data to the Excel file."""

from __future__ import annotations

import inspect
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

from .._base import available_methods, get_method
from .._optional import require
from ..ensemble.credit import CREDIT_BOUNDS
from .comparison import DEFAULT_METHODS


def run_methods():
    """Return the methods a run can use: those calibrated on saved probabilities."""
    return {
        name: cls
        for name, cls in available_methods().items()
        if cls.input in ("probabilities", "heads")
    }


@dataclass(frozen=True)
class RunConfig:
    """Checked settings shared by :func:`run_pipeline` and ``clauq-run``.

    Invalid settings raise ``ValueError`` when the object is created, before any data
    is read.

    Attributes
    ----------
    file
        NPZ with ``cal``, ``y_cal``, ``test`` and ``y_test``.
    method
        One method name, or ``"all"`` for the comparison of
        :data:`~clauq.pipeline.DEFAULT_METHODS`.
    alpha
        Target miscoverage, between 0 and 1.
    params
        Constructor arguments of the method, for example ``{"penalty": 0.05}``.
        Not allowed with ``"all"``, which uses the defaults.
    bins
        Number of confidence bins of the calibration error.
    output
        Also write the report to this JSON file.
    """

    file: str | Path
    method: str = "lac"
    alpha: float = 0.1
    params: Mapping[str, Any] = field(default_factory=dict)
    bins: int = 15
    output: str | Path | None = None

    def __post_init__(self):
        if not isinstance(self.file, str | Path) or not str(self.file):
            raise ValueError("file must be the path of an NPZ file")
        methods = run_methods()
        if self.method != "all" and self.method not in methods:
            raise ValueError(
                f"Unknown method {self.method!r}; choose from {['all', *methods]}"
            )
        if (
            isinstance(self.alpha, bool)
            or not isinstance(self.alpha, int | float)
            or not 0 < self.alpha < 1
        ):
            raise ValueError("alpha must be a number between 0 and 1")
        if (
            isinstance(self.bins, bool)
            or not isinstance(self.bins, int)
            or self.bins < 1
        ):
            raise ValueError("bins must be a positive integer")
        # Every wrong setting is a ValueError, so that clauq-run can report it.
        if not isinstance(self.params, Mapping):
            raise ValueError("params must map names to values")  # noqa: TRY004
        if self.params and self.method == "all":
            raise ValueError("params need a single method, not 'all'")
        if self.params:
            known = set(inspect.signature(methods[self.method]).parameters)
            unknown = sorted(set(self.params) - known)
            if unknown:
                raise ValueError(
                    f"{self.method} has no parameters {unknown}; it has {sorted(known)}"
                )
        if self.output is not None and not isinstance(self.output, str | Path):
            raise ValueError("output must be a path")

    @property
    def methods(self) -> tuple[str, ...]:
        """The method names this run evaluates."""
        return DEFAULT_METHODS if self.method == "all" else (self.method,)

    @classmethod
    def from_file(cls, path: str | Path, **overrides: Any) -> RunConfig:
        """Read settings from a JSON object. Keyword arguments replace its values."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Settings must be one JSON object")  # noqa: TRY004
        data.update(overrides)
        unknown = sorted(set(data) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"Unknown settings {unknown}")
        if "file" not in data:
            raise ValueError("Give the NPZ file")
        return cls(**data)


# What each kind of trained model gives, in the words of ``UncertaintyMethod.input``.
MODELS = {
    "baseline": ("probabilities", "scene"),
    "ensemble": ("draws",),
    "credit": ("credit",),
    "multihead": ("heads",),
    "dapm": ("probabilities", "scene", "draws"),
}
STUDY_NETWORKS = ("AlexNet", "GFNet", "ViT")
SCALINGS = ("minmax", "percentile", "standard", "none")


@dataclass
class PipelineConfig:
    """Settings of one full run, from the data files to the Excel file.

    Wrong settings raise ``ValueError`` when the object is created, before any data is
    read. ``data``, ``labels`` and the files of ``probabilities`` can also be arrays. In
    an NPZ or MAT file with several arrays, name one as ``"file.mat:name"``.

    Attributes
    ----------
    data
        Image (height, width, bands) or table (samples, features): NPY, NPZ, MAT or CSV.
    labels
        Label map or label vector in a file of its own, or a column name of a CSV
        ``data`` file.
    features
        Column names of a CSV table, or zero-based band numbers. Default: all.
    shape
        (height, width), if a CSV file lists the pixels of an image row by row.
    unlabelled
        Label value to leave out. ``"auto"`` means 0 for an image and nothing for a
        table; None means that every sample is labelled.
    class_names
        Names of the classes: a dict from label to name, or a list in label order.
    sizes, seed, split_file
        Shares or counts of the train, validation, calibration and test samples and the
        seed, as in :func:`split_labels`; or a split saved with :meth:`LabelSplit.save`.
        The seed is also used for training.
    scaling, percentiles
        ``"minmax"``, ``"percentile"`` (clip to the two percentiles, then min-max),
        ``"standard"`` or ``"none"``. The limits come from the training samples only.
    patch_size
        Side of the image patch around each pixel, an odd number.
    networks
        Names, or a dict from your name to the model: ``AlexNet``, ``GFNet``, ``ViT`` or
        any scikit-learn classifier, for example
        ``{"Forest": {"model": "RandomForestClassifier", "n_estimators": 300}}``.
    models
        What to train for each network: ``baseline``, ``ensemble``, ``credit`` (learns
        from the ensemble), ``multihead`` and ``dapm`` (on the frozen baseline).
        scikit-learn classifiers have ``baseline`` and ``ensemble``.
    epochs, batch_size, members, heads, credit_learning_rate
        Training settings. The defaults are those of the study.
    credit_bounds
        How the CREDIT student learns its bounds: ``around_mean`` builds them around its
        class probabilities, ``separate`` gives them outputs of their own, as in the study.
    dapm_epochs, dapm_draws, dapm_unlabelled
        Epochs of each DAPM stage, draws per sample, and the largest number of
        unlabelled samples it learns from.
    probabilities
        Saved class probabilities of networks trained elsewhere, by name: a file with
        the axes of the labels plus one column per class, or a dict with ``baseline``,
        ``ensemble`` or ``multihead``, the last two with the members or heads first.
        A name that is also in ``networks`` replaces the training of that model.
    methods
        Registered names, or a dict from your label to a name or to ``{"method": name}``
        with constructor arguments. ``models`` limits a method to some kinds of model,
        and ``smooth`` first smooths the probabilities over a window of the image.
        Each method runs on every model whose output it takes.
    alpha
        Target miscoverage.
    output_dir, export_excel, export_plots
        Folder of all results, and whether to write the workbook and the maps.
    parts
        Train only these and stop, for example ``["ViT"]`` or ``["ViT/ensemble_2"]``.
    continue_from
        Output folders of earlier runs whose finished steps are reused.
    """

    data: Any
    labels: Any
    features: Sequence[str | int] | None = None
    shape: Sequence[int] | None = None
    unlabelled: int | str | None = "auto"
    class_names: Mapping[Any, str] | Sequence[str] | None = None
    sizes: Sequence[float] = (0.6, 0.15, 0.125, 0.125)
    seed: int = 42
    split_file: str | Path | None = None
    scaling: str = "minmax"
    percentiles: Sequence[float] = (2, 98)
    patch_size: int = 9
    networks: Sequence[str] | Mapping[str, Any] = ()
    models: Sequence[str] = ("baseline",)
    epochs: int = 100
    batch_size: int = 128
    members: int = 5
    heads: int = 7
    credit_learning_rate: float = 3e-4
    credit_bounds: str = "around_mean"
    dapm_epochs: int = 20
    dapm_draws: int = 30
    dapm_unlabelled: int = 20000
    probabilities: Mapping[str, Any] = field(default_factory=dict)
    methods: Sequence[str] | Mapping[str, Any] = DEFAULT_METHODS
    alpha: float = 0.1
    output_dir: str | Path = "results"
    export_excel: bool = True
    export_plots: bool = True
    parts: Sequence[str] = ()
    continue_from: Sequence[str | Path] = ()

    def __post_init__(self):
        for name in ("networks", "models", "parts", "continue_from", "methods"):
            if isinstance(getattr(self, name), str | Path):
                setattr(self, name, (getattr(self, name),))
        numbers = ("epochs", "batch_size", "members", "heads", "patch_size")
        for name in (*numbers, "dapm_epochs", "dapm_draws", "dapm_unlabelled"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.patch_size % 2 == 0:
            raise ValueError("patch_size must be odd")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")  # noqa: TRY004
        if (
            isinstance(self.alpha, bool)
            or not isinstance(self.alpha, int | float)
            or not 0 < self.alpha < 1
        ):
            raise ValueError("alpha must be a number between 0 and 1")
        if self.scaling not in SCALINGS:
            raise ValueError(f"scaling must be one of {SCALINGS}")
        if self.credit_bounds not in CREDIT_BOUNDS:
            raise ValueError(f"credit_bounds must be one of {CREDIT_BOUNDS}")
        if len(self.percentiles) != 2 or not (
            0 <= self.percentiles[0] < self.percentiles[1] <= 100
        ):
            raise ValueError("percentiles needs two increasing numbers from 0 to 100")
        unknown = [m for m in self.models if m not in MODELS]
        if unknown:
            raise ValueError(f"Unknown models {unknown}; choose from {list(MODELS)}")
        self._check_networks()
        self._check_methods()
        jobs = self.jobs()
        for part in self.parts:
            if not any(in_part(job, part) for job in jobs):
                raise ValueError(f"No training step {part!r}; choose from {jobs}")

    def _check_networks(self):
        if not self.networks and not self.probabilities:
            raise ValueError("Give networks to train, or probabilities")
        for name, (model, params) in self.network_specs().items():
            if model in STUDY_NETWORKS:
                if params:
                    raise ValueError(f"{name}: {model} has no settings of its own")
                given = self.given(name)
                if (
                    "dapm" in self.models
                    and "baseline" in given
                    and ("ensemble" in given or "ensemble" not in self.models)
                ):
                    raise ValueError(
                        f"{name}: dapm needs a trained network, but the baseline comes "
                        "from a file. Add ensemble to models: dapm then uses member 1"
                    )
                continue
            known = set(sklearn_classifier(model)().get_params())
            if set(params) - known:
                raise ValueError(
                    f"{model} has no parameters {sorted(set(params) - known)}"
                )
            extra = [m for m in self.models if m not in ("baseline", "ensemble")]
            if extra:
                raise ValueError(f"{name}: {extra} need one of {list(STUDY_NETWORKS)}")
        for name in self.probabilities:
            extra = set(self.given(name)) - {"baseline", "ensemble", "multihead"}
            if extra:
                raise ValueError(f"probabilities of {name}: unknown {sorted(extra)}")
        names = [slug(n) for n in self.names()]
        if len(set(names)) != len(names):
            raise ValueError(f"Two networks would share a folder: {self.names()}")

    def _check_methods(self):
        specs = self.method_specs()
        if not specs:
            raise ValueError("Give at least one method")
        if len({slug(label) for label in specs}) != len(specs):
            raise ValueError(f"Two methods would share a folder: {list(specs)}")
        there = {m for name in self.names() for m in self.models_of(name)}
        for label, spec in specs.items():
            try:
                method = get_method(spec["method"], **spec["params"])
            except TypeError as e:
                raise ValueError(f"{label}: {e}") from e
            unknown = [m for m in spec["models"] or () if m not in MODELS]
            if unknown:
                raise ValueError(f"{label}: unknown models {unknown}")
            fits = [m for m in MODELS if method.input in MODELS[m]]
            if spec["models"] is not None:
                fits = [m for m in fits if m in spec["models"]]
            if not there & set(fits):
                raise ValueError(
                    f"{label} works on {method.input}. Add one of {fits} to models"
                    if fits
                    else f"{label} works on {method.input}, which no such model gives"
                )
            if spec["smooth"] is not None and method.input in ("draws", "credit"):
                raise ValueError(f"{label}: smooth does not work on {method.input}")

    def network_specs(self) -> dict[str, tuple[str, dict]]:
        """Return the model name and its parameters for each network to train."""
        entries = self.networks
        if not isinstance(entries, Mapping):
            entries = {name: name for name in entries}
        out = {}
        for name, entry in entries.items():
            entry = {"model": entry} if isinstance(entry, str) else dict(entry)
            if "model" not in entry:
                raise ValueError(f"Network {name}: give its model")
            out[str(name)] = (entry.pop("model"), entry)
        return out

    def method_specs(self) -> dict[str, dict]:
        """Return method name, parameters, models and smoothing for each label."""
        entries = self.methods
        if not isinstance(entries, Mapping):
            entries = {name: name for name in entries}
        out = {}
        for label, entry in entries.items():
            entry = {"method": entry} if isinstance(entry, str) else dict(entry)
            if "method" not in entry:
                raise ValueError(f"Method {label}: give its method name")
            models = entry.pop("models", None)
            out[str(label)] = {
                "method": entry.pop("method"),
                "models": [models] if isinstance(models, str) else models,
                "smooth": entry.pop("smooth", None),
                "params": entry,
            }
        return out

    def given(self, name) -> dict[str, Any]:
        """Return the saved probabilities of one network, by kind of model."""
        entry = self.probabilities.get(name, {})
        return dict(entry) if isinstance(entry, Mapping) else {"baseline": entry}

    def names(self) -> list[str]:
        """Return all networks: the trained ones, then those only given."""
        return list(dict.fromkeys([*self.network_specs(), *self.probabilities]))

    def models_of(self, name) -> list[str]:
        """Return the kinds of model one network has in this run."""
        trained = self.models if name in self.network_specs() else ()
        return [m for m in MODELS if m in trained or m in self.given(name)]

    def jobs(self) -> list[str]:
        """Return every training step, as ``network/step``."""
        out = []
        for name in self.network_specs():
            wanted, given = set(self.models), self.given(name)
            if "credit" in wanted:
                wanted.add("ensemble")
            if "dapm" in wanted and "baseline" not in given:
                wanted.add("baseline")
            for model in MODELS:
                if model in wanted and model not in given:
                    if model == "ensemble":
                        steps = [f"ensemble_{i + 1}" for i in range(self.members)]
                    else:
                        steps = [model]
                    out += [f"{name}/{step}" for step in steps]
        return out

    def to_dict(self) -> dict[str, Any]:
        """Return the settings as plain values. Arrays are only described."""
        return json.loads(json.dumps(asdict(self), default=_describe))

    @classmethod
    def from_file(cls, path: str | Path, **overrides: Any) -> PipelineConfig:
        """Read settings from a YAML or JSON file. Keyword arguments replace them."""
        text = Path(path).read_text(encoding="utf-8")
        if Path(path).suffix.lower() in (".yaml", ".yml"):
            yaml = require("yaml")
            try:
                data = yaml.safe_load(text)
            except yaml.YAMLError as e:
                raise ValueError(f"{path} is not valid YAML: {e}") from e
        else:
            data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("Settings must map names to values")  # noqa: TRY004
        data.update(overrides)
        unknown = sorted(set(data) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"Unknown settings {unknown}")
        missing = sorted({"data", "labels"} - set(data))
        if missing:
            raise ValueError(f"Missing settings {missing}")
        return cls(**data)


def in_part(job, part):
    """Whether a training step such as ``ViT/ensemble_2`` belongs to a part."""
    return job == part or job.startswith(part + ("_" if "/" in part else "/"))


def slug(name):
    """Return a name that is safe as a folder."""
    return re.sub(r"[^\w.-]+", "_", str(name)).strip("_.") or "_"


def sklearn_classifier(name):
    """Return a scikit-learn classifier class by its name."""
    from sklearn.utils import all_estimators

    found = dict(all_estimators(type_filter="classifier"))
    if name not in found:
        raise ValueError(
            f"Unknown network {name!r}; choose from {list(STUDY_NETWORKS)} or a "
            "scikit-learn classifier such as 'RandomForestClassifier'"
        )
    return found[name]


def _describe(value):
    if isinstance(value, np.ndarray):
        return f"array {value.dtype} {value.shape}"
    return value.item() if isinstance(value, np.generic) else str(value)

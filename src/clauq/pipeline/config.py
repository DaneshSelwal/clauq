"""Settings of one run on saved probabilities."""

from __future__ import annotations

import inspect
import json
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from .._base import available_methods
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

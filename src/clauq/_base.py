"""The rule that every uncertainty method in clauq follows.

A method is one class derived from :class:`UncertaintyMethod`:

* ``fit(X, y)`` learns what the method needs from held-out data and returns ``self``;
* ``predict(X)`` returns one label per sample;
* ``predict_proba(X)`` returns class probabilities, classes on the last axis;
* ``predict_result(X, alpha)`` returns an :class:`UncertaintyResult` with the label,
  probabilities, prediction set and per-sample uncertainty of each sample;
* ``predict_set(X, alpha)`` returns only the boolean sets.

``X`` is what the method works on, named by its ``input`` attribute (see
:data:`INPUTS`). Most methods work on the probabilities of an already fitted
classifier, so they apply to any model.

A class that sets ``name`` is registered under it. :func:`available_methods`,
:func:`get_method`, the pipeline, ``clauq-run`` and the contract tests then find it
without further edits.
"""

from __future__ import annotations

import importlib
import pkgutil
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from ._validation import indices, probabilities

INPUTS = {
    "probabilities": "class probabilities shaped (samples, classes)",
    "heads": "probabilities of several heads shaped (heads, samples, classes)",
    "draws": "ensemble members or stochastic draws shaped (draws, samples, classes)",
    "credit": "the dict of CREDIT outputs p_star, p_low, delta_p and au",
    "scene": "class probabilities of a whole scene shaped (height, width, classes)",
    "features": "the inputs of the wrapped classifier",
    "patches": "image patches shaped (samples, height, width, bands)",
}

# Every module of these subpackages is searched for methods.
_METHOD_PACKAGES = ("clauq.conformal", "clauq.ensemble", "clauq.spatial")
_REGISTRY: dict[str, type[UncertaintyMethod]] = {}


def check_alpha(alpha):
    """Return the miscoverage level as a float, or raise unless 0 < alpha < 1."""
    alpha = float(alpha)
    if not 0 < alpha < 1:
        raise ValueError(f"Expected 0 < alpha < 1, got {alpha}")
    return alpha


@dataclass(frozen=True, eq=False)
class UncertaintyResult:
    """What a method says about each sample.

    Attributes
    ----------
    method
        Registered name of the method.
    alpha
        Requested miscoverage level. Methods without calibration ignore it.
    prediction
        One label per sample.
    probabilities
        Class probabilities, classes on the last axis.
    sets
        Boolean prediction sets shaped like ``probabilities``, or None if the method
        gives none.
    uncertainty
        Named per-sample measures, each shaped like ``prediction``.
    bounds
        Lower and upper class probabilities, or None.
    """

    method: str
    alpha: float
    prediction: np.ndarray
    probabilities: np.ndarray
    sets: np.ndarray | None = None
    uncertainty: dict[str, np.ndarray] = field(default_factory=dict)
    bounds: tuple[np.ndarray, np.ndarray] | None = None


class UncertaintyMethod(ClassifierMixin, BaseEstimator, ABC):
    """Base class of every uncertainty method.

    Subclasses set ``name`` and ``input`` and implement :meth:`fit`,
    :meth:`predict_proba` and :meth:`predict_result`. ``fit`` must set ``classes_``.
    Set ``gives_sets = False`` for a method without prediction sets. As in
    scikit-learn, the constructor only stores its arguments.
    """

    name: ClassVar[str]
    input: ClassVar[str]
    gives_sets: ClassVar[bool] = True

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "name" in cls.__dict__:
            _register(cls)

    @abstractmethod
    def fit(self, X, y=None):
        """Learn from held-out data and return self."""

    @abstractmethod
    def predict_proba(self, X):
        """Return class probabilities with classes on the last axis."""

    @abstractmethod
    def predict_result(self, X, alpha=0.1) -> UncertaintyResult:
        """Return labels, probabilities, sets and uncertainty for each sample."""

    def predict(self, X):
        """Return the most probable label of each sample."""
        p = self.predict_proba(X)
        return self.classes_[p.argmax(-1)]

    def predict_set(self, X, alpha=0.1):
        """Return boolean prediction sets, one column per class in ``classes_``."""
        if not self.gives_sets:
            raise NotImplementedError(
                f"{type(self).__name__} does not give prediction sets"
            )
        return self.predict_result(X, alpha).sets


class CalibratedMethod(UncertaintyMethod):
    """Base for methods calibrated on held-out class probabilities.

    A subclass only sets ``name`` and implements :meth:`compute_sets`. ``fit`` takes
    calibration probabilities and zero-based class indices.
    """

    input = "probabilities"

    def _check(self, X):
        return probabilities(X, 3 if self.input == "heads" else 2)

    def fit(self, X, y):
        """Store calibration probabilities and their zero-based class indices."""
        p = self._check(X)
        self.y_cal_ = np.array(indices(y, *p.shape[-2:]))
        self.cal_ = np.array(p)
        self.classes_ = np.arange(p.shape[-1])
        return self

    @abstractmethod
    def compute_sets(self, cal, y_cal, test, alpha):
        """Return boolean sets (samples, classes) for the test probabilities."""

    def predict_proba(self, X):
        """Return the given probabilities, averaged over heads if there are several."""
        check_is_fitted(self, "cal_")
        p = self._check(X)
        if p.shape[-1] != len(self.classes_):
            raise ValueError(f"Expected {len(self.classes_)} class columns")
        return p.mean(0) if self.input == "heads" else p

    def predict_result(self, X, alpha=0.1):
        """Return labels, probabilities, sets and set sizes."""
        alpha = check_alpha(alpha)
        p = self.predict_proba(X)
        sets = self.compute_sets(self.cal_, self.y_cal_, self._check(X), alpha)
        return UncertaintyResult(
            method=self.name,
            alpha=alpha,
            prediction=self.classes_[p.argmax(-1)],
            probabilities=p,
            sets=sets,
            uncertainty={"set_size": sets.sum(-1)},
        )


def _register(cls):
    if getattr(cls, "input", None) not in INPUTS:
        raise TypeError(f"{cls.__name__}.input must be one of {sorted(INPUTS)}")
    old = _REGISTRY.get(cls.name)
    if old is not None and (old.__module__, old.__qualname__) != (
        cls.__module__,
        cls.__qualname__,
    ):
        raise ValueError(f"Method name {cls.name!r} is already used by {old!r}")
    _REGISTRY[cls.name] = cls


def _load():
    for package in _METHOD_PACKAGES:
        path = importlib.import_module(package).__path__
        for module in pkgutil.iter_modules(path):
            importlib.import_module(f"{package}.{module.name}")


def available_methods(input: str | None = None) -> dict[str, type[UncertaintyMethod]]:
    """Return the registered methods by name, optionally only those for one input.

    DAPM needs TensorFlow, so it appears once ``clauq.models.dapm`` is imported.
    """
    _load()
    return {
        name: cls
        for name, cls in sorted(_REGISTRY.items())
        if input is None or cls.input == input
    }


def get_method(name: str, **params: Any) -> UncertaintyMethod:
    """Build a registered method from its name and constructor arguments."""
    methods = available_methods()
    if name not in methods:
        raise ValueError(f"Unknown method {name!r}; choose from {list(methods)}")
    return methods[name](**params)

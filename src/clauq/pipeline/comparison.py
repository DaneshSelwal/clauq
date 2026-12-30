"""Compare prediction sets on a common calibration and evaluation split."""

import numpy as np

from .._base import get_method
from ..metrics import classification_report, set_report

DEFAULT_METHODS = ("lac", "aps", "raps", "saps", "class_conditional", "clustered")


class Comparison(dict):
    """The report of :func:`compare`: a plain dict that also gives one table."""

    def __init__(self, report, counts):
        super().__init__(report)
        self._counts = counts

    def table(self) -> list[dict]:
        """Return one row per method, for example for ``pandas.DataFrame``.

        ``lowest_class`` is the zero-based class with the lowest coverage. ``one``,
        ``several`` and ``none`` count the test samples whose set has one class, more
        than one or none. With a scene, the ``scene_`` columns count all its pixels.
        """
        rows = []
        for name, report in self["methods"].items():
            rows.append(
                {
                    "method": name,
                    "accuracy": self["classification"]["accuracy"],
                    **_summary(report),
                    **self._counts[name],
                }
            )
        return rows


def _summary(report):
    by_class = [np.inf if c is None else c for c in report["class_coverage"]]
    return {
        "coverage": report["coverage"],
        "lowest_class_coverage": min(by_class),
        "lowest_class": int(np.argmin(by_class)),
        "mean_set_size": report["mean_size"],
    }


def _count(sets, prefix=""):
    size = sets.sum(-1)
    return {
        f"{prefix}one": int((size == 1).sum()),
        f"{prefix}several": int((size > 1).sum()),
        f"{prefix}none": int((size == 0).sum()),
    }


def compare(
    cal,
    y_cal,
    test,
    y_test,
    alpha=0.1,
    *,
    methods=DEFAULT_METHODS,
    bins=15,
    scene=None,
):
    """Evaluate methods with shared held-out labels and no test-time tuning.

    methods holds registered names that work on class probabilities. The default is the
    six split conformal methods of :data:`DEFAULT_METHODS`, each with default settings.
    The first four arguments can come from one saved split:
    ``compare(*split.held_out(p), alpha=0.05)``.

    scene is optional: class probabilities of every pixel, shaped (..., classes). The
    methods then also predict the whole scene, and the table counts its pixels.

    Returns a :class:`Comparison`, a dict whose ``table()`` gives one row per method.
    """
    baseline = classification_report(y_test, test, bins)
    if scene is not None:
        scene = np.asarray(scene)
        scene = scene.reshape(-1, scene.shape[-1])
    reports, counts = {}, {}
    for m in methods:
        method = get_method(m).fit(cal, y_cal)
        sets = method.predict_set(test, alpha)
        reports[m] = set_report(y_test, sets, alpha=alpha)
        counts[m] = _count(sets)
        if scene is not None:
            counts[m].update(_count(method.predict_set(scene, alpha), "scene_"))
    return Comparison({"classification": baseline, "methods": reports}, counts)

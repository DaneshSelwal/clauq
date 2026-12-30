"""One stratified split of the labelled samples, saved once and used by every model."""

from __future__ import annotations

import hashlib
import math
import zipfile
import zlib
from dataclasses import dataclass, fields
from functools import cached_property
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from .._validation import probabilities

SETS = ("train", "validation", "calibration", "test")
_FORMAT = "clauq-split-1"


@dataclass(frozen=True, eq=False)
class LabelSplit:
    """Train, validation, calibration and test samples of one label array.

    Make one with :func:`split_labels` or :func:`load_split`. Creating it raises
    ``ValueError`` unless the four sets are disjoint and together hold every labelled
    sample. The arrays are read-only.

    Attributes
    ----------
    labels
        The integer label array, for example a (height, width) label map.
    train, validation, calibration, test
        Positions in ``labels.ravel()``, in the order in which they were drawn.
    seed
        Seed of the split.
    unlabelled
        Label value of samples outside the split, or None if every sample is labelled.
    """

    labels: np.ndarray
    train: np.ndarray
    validation: np.ndarray
    calibration: np.ndarray
    test: np.ndarray
    seed: int
    unlabelled: int | None = 0

    def __post_init__(self):
        for name in ("labels", *SETS):
            a = np.array(getattr(self, name))
            if a.dtype.kind not in "iu" or not a.size:
                raise ValueError(f"{name} must be a non-empty integer array")
            a = a.astype(np.int64)
            a.flags.writeable = False
            object.__setattr__(self, name, a)
        if any(getattr(self, name).ndim != 1 for name in SETS):
            raise ValueError("The four sets must be one-dimensional")
        together = np.sort(np.concatenate([getattr(self, name) for name in SETS]))
        if (together[1:] == together[:-1]).any():
            raise ValueError("A sample is in the split more than once")
        if not np.array_equal(together, _labelled(self.labels, self.unlabelled)):
            raise ValueError("The four sets must hold exactly the labelled samples")

    @property
    def sizes(self) -> dict[str, int]:
        """Number of samples in each set."""
        return {name: len(getattr(self, name)) for name in SETS}

    @property
    def masks(self) -> dict[str, np.ndarray]:
        """One boolean array per set, shaped like ``labels``."""
        out = {}
        for name in SETS:
            mask = np.zeros(self.labels.size, bool)
            mask[getattr(self, name)] = True
            out[name] = mask.reshape(self.labels.shape)
        return out

    @cached_property
    def classes(self) -> np.ndarray:
        """The label values, sorted. Column k of the probabilities is ``classes[k]``."""
        return np.unique(self.labels.ravel()[_labelled(self.labels, self.unlabelled)])

    @cached_property
    def checksum(self) -> str:
        """SHA-256 over the labels, the four sets, the seed and the unlabelled value."""
        h = hashlib.sha256(f"{_FORMAT}|{self.seed}|{self.unlabelled}".encode())
        for name in ("labels", *SETS):
            a = getattr(self, name)
            h.update(f"|{name}{a.shape}|".encode())
            h.update(a.astype("<i8").tobytes())
        return h.hexdigest()

    def y(self, name: str) -> np.ndarray:
        """Zero-based class indices of one set, in the order of its positions."""
        return np.searchsorted(self.classes, self.labels.ravel()[self._set(name)])

    def take(self, values, name: str) -> np.ndarray:
        """Rows of one set from an array whose first axes are those of ``labels``."""
        values, shape = np.asarray(values), self.labels.shape
        if values.shape[: len(shape)] != shape:
            raise ValueError(f"Expected an array that starts with the axes {shape}")
        # Not a reshape: that would copy every row of a sliding-window view first.
        return values[np.unravel_index(self._set(name), shape)]

    def held_out(self, p) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``cal, y_cal, test, y_test``, the first arguments of :func:`compare`.

        p holds class probabilities for every sample: the axes of ``labels``, then one
        column per class in the order of :attr:`classes`.
        """
        cal, test = self.take(p, "calibration"), self.take(p, "test")
        if probabilities(cal).shape[1] != len(self.classes):
            raise ValueError(f"Expected {len(self.classes)} class columns")
        return cal, self.y("calibration"), test, self.y("test")

    def save(self, path: str | Path) -> None:
        """Write the split, its labels and its checksum to one NPZ file."""
        values = {f.name: getattr(self, f.name) for f in fields(self)}
        if self.unlabelled is None:
            values["unlabelled"] = np.empty(0, np.int64)
        # A file object keeps the given name: NumPy would add ".npz" to a path.
        with open(path, "wb") as file:
            np.savez_compressed(file, format=_FORMAT, checksum=self.checksum, **values)

    def _set(self, name):
        if name not in SETS:
            raise ValueError(f"Unknown set {name!r}; choose from {list(SETS)}")
        return getattr(self, name)


def _labelled(labels, unlabelled):
    if unlabelled is None:
        return np.arange(labels.size)
    return np.flatnonzero(labels.ravel() != unlabelled)


def _counts(sizes, n):
    sizes = tuple(sizes)
    whole = all(
        isinstance(s, int | np.integer) and not isinstance(s, bool) for s in sizes
    )
    if len(sizes) != 4 or not all(s > 0 for s in sizes):
        raise ValueError(f"sizes needs four positive numbers, for {', '.join(SETS)}")
    if whole:
        if sum(sizes) != n:
            raise ValueError(f"sizes add up to {sum(sizes)}, not {n} labelled samples")
        return tuple(int(s) for s in sizes)
    if not math.isclose(sum(sizes), 1):
        raise ValueError("Give sizes as shares that add up to 1, or as sample counts")
    a, b, c, d = sizes
    # The rounding of train_test_split. The small margin absorbs floating-point error.
    first = math.floor(n * (a + b) + 1e-9)
    validation = math.ceil(first * b / (a + b) - 1e-9)
    test = math.ceil((n - first) * d / (c + d) - 1e-9)
    return first - validation, validation, n - first - test, test


def split_labels(
    labels, *, sizes=(0.6, 0.15, 0.125, 0.125), seed=42, unlabelled=0
) -> LabelSplit:
    """Make one stratified random split into train, validation, calibration and test.

    The labelled samples are divided three times with scikit-learn's
    ``train_test_split`` and the same seed: training and validation from the rest, then
    training from validation, then calibration from test.

    Neighbouring pixels of an image can land in different sets, so patches cut around
    them overlap. Use :func:`clauq.spatial.spatial_split` to keep the sets apart.

    Parameters
    ----------
    labels
        Integer labels of any shape, for example (height, width) or (samples,).
    sizes
        Four shares that add up to 1, or four sample counts that add up to the number of
        labelled samples.
    seed
        Nonnegative integer.
    unlabelled
        Label value to leave out. Pass None if every sample is labelled, for example
        with classes numbered from 0.
    """
    labels = np.asarray(labels)
    if labels.dtype.kind not in "iu" or not labels.size:
        raise ValueError("labels must be a non-empty integer array")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if unlabelled is not None:
        unlabelled = int(unlabelled)
    where = _labelled(labels, unlabelled)
    train, validation, calibration, test = _counts(sizes, len(where))

    def divide(positions, first, second):
        return train_test_split(
            positions,
            train_size=first,
            test_size=second,
            random_state=seed,
            stratify=labels.ravel()[positions],
        )

    fit, held_out = divide(where, train + validation, calibration + test)
    return LabelSplit(
        labels,
        *divide(fit, train, validation),
        *divide(held_out, calibration, test),
        seed=seed,
        unlabelled=unlabelled,
    )


def load_split(path: str | Path, labels=None, *, checksum=None) -> LabelSplit:
    """Load a saved split, or raise ``ValueError`` if it is not the expected one.

    The checksum stored in the file is always checked. Pass labels to check that the
    split was made for exactly these labels, and checksum to check it against a value
    written down elsewhere.
    """
    try:
        with np.load(path, allow_pickle=False) as data:
            values = {name: data[name] for name in data.files}
        if str(values.pop("format")) != _FORMAT:
            raise ValueError("unknown format")
        stored = str(values.pop("checksum"))
        left_out = values["unlabelled"]
        values["unlabelled"] = int(left_out) if left_out.size else None
        values["seed"] = int(values["seed"])
        split = LabelSplit(**values)
    except (
        AttributeError,
        EOFError,
        KeyError,
        TypeError,
        ValueError,
        zipfile.BadZipFile,
        zlib.error,
    ) as e:
        raise ValueError(f"{path} is damaged or is not a split file: {e}") from e
    if split.checksum != stored:
        raise ValueError(f"{path} was changed after it was saved: wrong checksum")
    if checksum is not None and split.checksum != checksum:
        raise ValueError(f"{path} holds another split: checksum {split.checksum}")
    if labels is not None and not np.array_equal(split.labels, np.asarray(labels)):
        raise ValueError(f"{path} was made for other labels")
    return split

"""Load and check the data, scale it, and cut patches."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from .._optional import require

FILES = (".npy", ".npz", ".mat", ".csv")


@dataclass
class Data:
    """Checked data: an image (height, width, bands) or a table (samples, features)."""

    values: np.ndarray
    labels: np.ndarray
    unlabelled: int | None
    class_names: list[str]

    @property
    def is_image(self) -> bool:
        """Whether the samples are the pixels of an image."""
        return self.values.ndim == 3

    @cached_property
    def sha256(self) -> str:
        """Checksum of the loaded values."""
        return array_sha256(self.values)


def array_sha256(a):
    """Return the SHA-256 of the type, shape and values of an array."""
    h = hashlib.sha256(f"{a.dtype.str}{a.shape}".encode())
    h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def read_array(source):
    """Read one array from an array, or from a NPY, NPZ, MAT or CSV file.

    ``file.npz:name`` and ``file.mat:name`` pick one of several arrays.
    """
    if not isinstance(source, str | Path):
        return np.asarray(source)
    path, _, name = str(source).rpartition(":")
    if Path(path).suffix.lower() not in (".npz", ".mat"):
        path, name = str(source), ""
    suffix = Path(path).suffix.lower()
    if suffix not in FILES:
        raise ValueError(f"{path}: use one of {FILES}")
    if suffix == ".npy":
        return np.load(path, allow_pickle=False)
    if suffix == ".csv":
        return require("pandas").read_csv(path).to_numpy()
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as file:
            return file[_pick(path, name, file.files)]
    from scipy.io import loadmat

    file = loadmat(path)
    return file[_pick(path, name, [k for k in file if not k.startswith("__")])]


def _pick(path, name, names):
    if not name and len(names) == 1:
        return names[0]
    if name not in names:
        raise ValueError(f"{path} has the arrays {names}. Write '{path}:name'")
    return name


def load_data(config) -> Data:
    """Load the data and labels of a :class:`PipelineConfig` and check that they fit."""
    source, labels, features = config.data, config.labels, config.features
    is_csv = isinstance(source, str | Path) and str(source).lower().endswith(".csv")
    is_column = (
        isinstance(labels, str)
        and Path(labels.rpartition(":")[0] or labels).suffix.lower() not in FILES
    )
    if is_column and not is_csv:
        raise ValueError("labels can be a column name only if data is a CSV file")
    if is_csv:
        frame = require("pandas").read_csv(source)
        frame.columns = [str(c).strip() for c in frame.columns]
        wanted = [labels] if is_column else []
        names = [f for f in features or () if isinstance(f, str)]
        missing = [c for c in wanted + names if c not in frame.columns]
        if missing:
            raise ValueError(f"{source} has no columns {missing}")
        if is_column:
            labels = frame.pop(labels).to_numpy()
        if names:
            frame, features = frame[list(features)], None
        values = frame.to_numpy()
    else:
        values = read_array(source)
    if not is_column:
        labels = read_array(labels)
    if config.shape is not None:
        values = values.reshape(*config.shape, -1)
        labels = labels.reshape(config.shape)
    if labels.ndim > 1 and values.ndim == labels.ndim and labels.shape[-1] == 1:
        labels = labels[..., 0]  # one column, or a map with a band axis
    if labels.ndim == 2 and values.ndim == 2 and values.shape == labels.shape:
        values = values[..., None]  # an image with one band
    if features is not None:
        values = values[..., list(features)]
    if values.ndim not in (2, 3) or values.shape[:-1] != labels.shape:
        raise ValueError(
            "Expected an image (height, width, bands) with a label map, or a table "
            f"(samples, features) with one label each. Got {values.shape} and "
            f"{labels.shape}"
        )
    try:
        values = np.asarray(values, dtype=np.float32)
    except ValueError as e:
        raise ValueError(f"The data must be numbers: {e}") from e
    if not np.isfinite(values).all():
        raise ValueError("The data has missing or infinite values")
    unlabelled = config.unlabelled
    if unlabelled == "auto":
        unlabelled = 0 if values.ndim == 3 else None
    labels, unlabelled, classes = _integer_labels(labels, unlabelled)
    return Data(values, labels, unlabelled, _names(classes, config.class_names))


def _integer_labels(labels, unlabelled):
    if labels.dtype.kind == "f" and np.array_equal(labels, np.rint(labels)):
        labels = labels.astype(np.int64)
    if labels.dtype.kind in "iub":
        labels = labels.astype(np.int64)
        if isinstance(unlabelled, str):
            raise ValueError(
                f"The labels are numbers, but unlabelled is {unlabelled!r}"
            )
        return labels, unlabelled, np.unique(labels[labels != unlabelled]).tolist()
    if labels.dtype.kind == "f" or any(not isinstance(v, str) for v in labels.ravel()):
        raise ValueError("Every label must be a whole number or a name")
    # Class names: number them from 1 in sorted order and keep 0 for unlabelled.
    text = labels.astype(str)
    left_out = text == str(unlabelled)
    classes = np.unique(text[~left_out])
    codes = np.where(left_out, 0, np.searchsorted(classes, text) + 1)
    return codes, 0 if left_out.any() else None, classes.tolist()


def _names(classes, given):
    if len(classes) < 2:
        raise ValueError(f"Need at least two classes, found {classes}")
    if given is None:
        return [str(c) for c in classes]
    if not isinstance(given, Mapping):
        if len(given) != len(classes):
            raise ValueError(f"class_names needs one name for each of {classes}")
        given = dict(zip(classes, given))
    given = {str(k): v for k, v in given.items()}
    if set(given) - {str(c) for c in classes}:
        raise ValueError(f"class_names must use the labels {classes}")
    return [f"{c} {given[str(c)]}" if str(c) in given else str(c) for c in classes]


def scale(values, training, scaling="minmax", percentiles=(2, 98)):
    """Scale each band or feature with limits taken from the training samples only.

    Returns the scaled values and the two arrays used: ``(values - low) / span``.
    Percentile scaling first clips the values to its limits.
    """
    if scaling == "none":
        n = values.shape[-1]
        return values, np.zeros(n), np.ones(n)
    if scaling == "standard":
        low, span = (
            training.mean(0, dtype=np.float64),
            training.std(0, dtype=np.float64),
        )
        high = low + span
    elif scaling == "percentile":
        low, high = np.percentile(training, percentiles, axis=0)
        values = np.clip(values, low, high)
    else:
        low, high = training.min(0), training.max(0)
    # A constant band becomes 0 instead of a division by zero.
    span = np.where(high > low, high - low, 1)
    return ((values - low) / span).astype(np.float32), low, span


class Samples:
    """The model inputs by position: patches of an image, or rows of a table."""

    def __init__(self, values, patch_size=9):
        self.shape = values.shape[:-1]
        if values.ndim == 3:
            pad = patch_size // 2
            padded = np.pad(values, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
            # A view: patches are only copied for the positions that are asked for.
            values = np.lib.stride_tricks.sliding_window_view(
                padded, (patch_size, patch_size), axis=(0, 1)
            ).transpose(0, 1, 3, 4, 2)
        self.view = values

    def __len__(self):
        return int(np.prod(self.shape))

    def __getitem__(self, positions):
        return self.view[np.unravel_index(positions, self.shape)]

    def map(self, function, axis=0, block=4096):
        """Apply a function to all samples in blocks and join its results."""
        n = len(self)
        parts = [
            np.asarray(function(self[np.arange(i, min(i + block, n))]), np.float32)
            for i in range(0, n, block)
        ]
        return np.concatenate(parts, axis)

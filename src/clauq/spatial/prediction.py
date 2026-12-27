"""Class probabilities for every pixel of an image."""

import numpy as np

from .._validation import probabilities


def predict_scene(model, image, *, patch_size=9, batch_size=128):
    """Map HWC bands to HWC probabilities from a Keras model or custom callable.

    A callable receives NHWC patches and returns (batch, classes) probabilities.
    A scikit-learn estimator with predict_proba receives flattened patches.
    """
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3 or min(image.shape) < 1 or not np.isfinite(image).all():
        raise ValueError("Provide a finite (height,width,bands) array")
    if (
        not isinstance(patch_size, int)
        or patch_size < 1
        or patch_size % 2 == 0
        or not isinstance(batch_size, int)
        or batch_size < 1
    ):
        raise ValueError("Use an odd positive patch_size and a positive batch_size")
    h, w, _ = image.shape
    pad = patch_size // 2
    padded = np.pad(image, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (patch_size, patch_size), axis=(0, 1)
    ).transpose(0, 1, 3, 4, 2)
    for start in range(0, h * w, batch_size):
        ids = np.arange(start, min(h * w, start + batch_size))
        batch = windows[ids // w, ids % w]
        if hasattr(model, "predict_proba"):
            raw = model.predict_proba(batch.reshape(len(batch), -1))
        else:
            raw = model(batch)
        p = probabilities(raw)
        if not start:
            out = np.empty((h * w, p.shape[1]), dtype=np.float32)
        if p.shape != (len(ids), out.shape[1]):
            raise ValueError("Return one row per patch with consistent class columns")
        out[ids] = p / p.sum(axis=1, keepdims=True)
    return out.reshape(h, w, -1)

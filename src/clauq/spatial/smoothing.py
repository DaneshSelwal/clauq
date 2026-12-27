"""Neighbourhood smoothing of scores and probabilities on a classified scene."""

import numpy as np
from scipy.ndimage import convolve1d, uniform_filter

from .._validation import probabilities
from ..conformal import scores


def spatial_scores(scene, window=3, strength=0.5, method="aps", **kwargs):
    """Smooth candidate scores using valid neighbours, excluding the centre."""
    p = np.asarray(scene)
    if (
        p.ndim != 3
        or not isinstance(window, int)
        or window < 3
        or window % 2 == 0
        or not 0 <= strength <= 1
    ):
        raise ValueError(
            "Expected (height,width,classes), odd window >=3 and strength in [0,1]"
        )
    s = scores(p.reshape(-1, p.shape[-1]), method, **kwargs).reshape(p.shape)

    # Fixed local sums keep ties at the threshold independent of tile boundaries.
    kernel = np.ones(window)

    def box(a):
        horizontal = convolve1d(a, kernel, axis=1, mode="constant")
        return convolve1d(horizontal, kernel, axis=0, mode="constant")

    count = np.rint(box(np.ones_like(s[:, :, :1]))) - 1
    neighbours = np.divide(box(s) - s, count, out=s.copy(), where=count > 0)
    return (1 - strength) * s + strength * neighbours


def smooth_probabilities(p, window=3, strength=0.5, iterations=1):
    """Blend each pixel's probabilities with the mean of its in-image neighbours.

    p has shape (height, width, classes), or (heads, height, width, classes) to smooth
    every head. Each pass sets p <- (1 - strength) p + strength * neighbour mean and
    renormalises. Neighbours outside the image are left out (no edge padding). This is
    the probability smoothing of the study's spatial Multi-CP (stage 11).
    """
    a = np.asarray(p, dtype=np.float64)
    if a.ndim == 4:
        return np.stack(
            [smooth_probabilities(h, window, strength, iterations) for h in a]
        )
    if a.ndim != 3 or not np.isfinite(a).all():
        raise ValueError("Expected finite (height, width, classes) probabilities")
    if not isinstance(window, int) or window < 3 or window % 2 == 0:
        raise ValueError("window must be an odd integer of at least 3")
    if not 0 <= strength <= 1 or not isinstance(iterations, int) or iterations < 0:
        raise ValueError("Use 0 <= strength <= 1 and a nonnegative integer iterations")
    w = window
    ones = np.ones(a.shape[:2])
    count = uniform_filter(ones, size=w, mode="constant") * w * w - ones
    for _ in range(iterations):
        total = uniform_filter(a, size=(w, w, 1), mode="constant") * w * w - a
        mean = np.where(
            count[..., None] > 0, total / np.maximum(count[..., None], 1e-12), a
        )
        # Clip rounding residue of the box-filter difference (about -1e-16).
        mean = np.maximum(mean, 0.0)
        a = (1.0 - strength) * a + strength * mean
        a = a / np.maximum(a.sum(-1, keepdims=True), 1e-12)
    return a


def sacp_scores(scene, window=3, strength=0.5, *, seed=42, iterations=1):
    """Stage 02 randomized APS on a whole scene, with replicated edge pixels.

    Draw once per pixel in row-major order. Use the same score cube for
    calibration and evaluation. Call on the entire scene, never on isolated tiles.
    """
    cube = probabilities(scene, ndim=3)
    if (
        not isinstance(window, int)
        or window < 3
        or window % 2 == 0
        or not 0 <= strength <= 1
        or not isinstance(iterations, int)
        or iterations < 0
    ):
        raise ValueError(
            "Expected odd window >= 3, strength in [0,1] and nonnegative iterations"
        )
    p = cube.reshape(-1, cube.shape[-1])
    order = np.argsort(-p, axis=1)
    ranked = np.take_along_axis(p, order, axis=1)
    u = np.random.default_rng(seed).random((len(p), 1))
    s = np.empty_like(p)
    np.put_along_axis(s, order, ranked.cumsum(1) - ranked + u * ranked, axis=1)
    s = s.reshape(cube.shape)
    for _ in range(iterations):
        total = uniform_filter(s, size=(window, window, 1), mode="nearest") * window**2
        s = (1 - strength) * s + strength * ((total - s) / (window**2 - 1))
    return s

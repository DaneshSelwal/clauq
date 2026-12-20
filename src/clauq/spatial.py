"""Scene-level tools. Spatial dependence can break exchangeability."""

import numpy as np
from scipy.ndimage import convolve1d, maximum_filter

from .conformal import scores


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


def spatial_split(labels, block=10, patch=9, random_state=42):
    """Return disjoint masks for a 2D label map. Zero denotes unlabelled pixels."""
    y = np.asarray(labels)
    if (
        y.ndim != 2
        or y.dtype.kind not in "iu"
        or (y < 0).any()
        or not isinstance(block, int)
        or block < 1
        or not isinstance(patch, int)
        or patch < 1
        or patch % 2 == 0
    ):
        raise ValueError(
            "Provide nonnegative integer labels, positive block and odd patch"
        )
    coords = np.argwhere(y > 0)
    blocks, idx = np.unique(coords // block, axis=0, return_inverse=True)
    if len(blocks) < 4:
        raise ValueError("Need at least four labelled blocks")
    _, classes = np.unique(y[y > 0], return_inverse=True)
    counts = np.zeros((len(blocks), classes.max() + 1))
    np.add.at(counts, (idx.ravel(), classes.ravel()), 1)
    # Reproduce v2 arithmetic exactly. Rounding to 0.60/0.15 changes DIAS block ties.
    target = np.array([0.75 * (1 - 0.20), 0.75 * 0.20, 0.125, 0.125])[
        :, None
    ] * counts.sum(0)
    have = np.zeros_like(target)
    order = np.random.default_rng(random_state).permutation(len(blocks))
    rarity = (counts / counts.sum(0)).max(1)
    roles = np.empty(len(blocks), int)
    for i in order[np.argsort(-rarity[order], kind="stable")]:
        r = np.argmax(((target - have) / np.maximum(target, 1) * counts[i]).sum(1))
        roles[i] = r
        have[r] += counts[i]
    grid = np.full(y.shape, -1)
    grid[y > 0] = roles[idx.ravel()]
    guard = maximum_filter(grid >= 2, size=patch)
    grid[(grid < 2) & guard] = -1
    masks = {
        name: grid == i
        for i, name in enumerate(("train", "validation", "calibration", "evaluation"))
    }
    if not all(m.any() for m in masks.values()):
        raise ValueError(
            "Empty partition after guarding. Inspect the block and patch sizes."
        )
    return masks


def smooth_probabilities(p, window=3, strength=0.5, iterations=1):
    """Blend each pixel's probabilities with the mean of its in-image neighbours.

    p has shape (height, width, classes), or (heads, height, width, classes) to smooth
    every head. Each pass sets p <- (1 - strength) p + strength * neighbour mean and
    renormalises. Neighbours outside the image are left out (no edge padding). This is
    the probability smoothing of the study's spatial Multi-CP (stage 11).
    """
    from scipy.ndimage import uniform_filter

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
    from scipy.ndimage import uniform_filter

    from .conformal import probabilities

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


def predict_scene(model, image, *, patch_size=9, batch_size=128):
    """Map HWC bands to HWC probabilities from a Keras model or custom callable.

    A callable receives NHWC patches and returns (batch, classes) probabilities.
    A scikit-learn estimator with predict_proba receives flattened patches.
    """
    from .conformal import probabilities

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

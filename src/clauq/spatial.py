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
    target = np.array([0.60, 0.15, 0.125, 0.125])[:, None] * counts.sum(0)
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

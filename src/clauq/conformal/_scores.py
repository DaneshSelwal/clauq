"""Candidate-label scores: LAC, APS, RAPS and SAPS."""

import numpy as np

from .._validation import probabilities


def scores(
    p,
    method="lac",
    *,
    penalty=0.01,
    k_reg=1,
    weight=0.1,
    rng=None,
    penalty_offset=False,
):
    """Candidate-label scores. Pass a NumPy Generator for randomized ranks.

    With penalty_offset, randomized RAPS also scales the current rank's penalty by
    the random offset, as the Multi-CP reference code does (scores of p + penalty).
    """
    p = probabilities(p)
    if method == "lac":
        return 1 - p
    if method not in ("aps", "raps", "saps"):
        raise ValueError("Choose lac, aps, raps or saps")
    if not (
        np.isfinite([penalty, weight]).all()
        and penalty >= 0
        and weight > 0
        and isinstance(k_reg, int)
        and k_reg >= 0
    ):
        raise ValueError("Invalid rank score parameters")
    order = np.argsort(-p, axis=1, kind="stable")
    sorted_p = np.take_along_axis(p, order, axis=1)
    rank = np.arange(1, p.shape[1] + 1)
    u = 1 if rng is None else rng.random((len(p), 1))
    result = np.cumsum(sorted_p, axis=1) - (1 - u) * sorted_p
    if method == "raps":
        result += penalty * np.maximum(rank - k_reg, 0)
        if penalty_offset:
            result -= (1 - u) * penalty * (rank > k_reg)
    if method == "saps":
        top = sorted_p[:, :1]
        result = np.where(rank == 1, u * top, top + weight * (rank - 2 + u))
    return np.take_along_axis(result, np.argsort(order, axis=1), axis=1)

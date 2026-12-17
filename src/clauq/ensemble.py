"""Uncertainty summaries for ensembles and posterior draws."""

import numpy as np
from scipy.special import entr

from .conformal import probabilities


def credal_sets(lower, upper):
    """Retain every label whose upper bound reaches the largest lower bound."""
    lo, hi = np.asarray(lower, float), np.asarray(upper, float)
    if (
        lo.ndim != 2
        or lo.shape != hi.shape
        or min(lo.shape) < 1
        or not np.all((0 <= lo) & (lo <= hi) & (hi <= 1))
        or (lo.sum(1) > 1 + 1e-6).any()
        or (hi.sum(1) < 1 - 1e-6).any()
    ):
        raise ValueError("Infeasible probability bounds")
    return hi >= lo.max(1, keepdims=True)


def ensemble_report(draws):
    """Input shape (members, samples, classes). Entropy units are log(number of classes)."""
    p = probabilities(draws, 3)
    mean = p.mean(0)

    def entropy(a):
        return entr(a).sum(-1) / np.log(a.shape[-1])

    total = entropy(mean)
    aleatoric = entropy(p).mean(0)
    lo, hi = p.min(0), p.max(0)
    return {
        "mean": mean,
        "total": total,
        "aleatoric": aleatoric,
        "epistemic": np.maximum(total - aleatoric, 0),
        "lower": lo,
        "upper": hi,
        "sets": credal_sets(lo, hi),
        "flip_rate": (p.argmax(-1) != mean.argmax(-1)).mean(0),
    }

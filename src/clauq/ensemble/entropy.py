"""Entropy decomposition of ensemble members or posterior draws."""

import numpy as np
from scipy.special import entr

from .._validation import probabilities
from .credal import credal_sets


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

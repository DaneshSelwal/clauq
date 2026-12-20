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


def flip_rate(draws, threshold=0.05):
    """Per-sample instability of the top label across stochastic draws.

    draws has shape (draws, samples, classes), for example from
    :meth:`clauq.dapm.DAPM.sample`. The predicted class is the argmax of the mean
    probability. The flip rate is the share of draws whose own argmax differs from it;
    a sample is uncertain when the rate exceeds threshold (the study's stage 09 rule).
    The gap is the mean probability of the top class minus that of the runner-up.
    """
    p = probabilities(draws, 3)
    if not 0 <= threshold < 1:
        raise ValueError("threshold must lie in [0, 1)")
    mean = p.mean(0)
    order = np.argsort(-mean, axis=1)
    top, second = order[:, 0], order[:, 1]
    rate = (p.argmax(-1) != top).mean(0)
    rows = np.arange(len(top))
    return {
        "prediction": top,
        "flip_rate": rate,
        "uncertain": rate > threshold,
        "gap": mean[rows, top] - mean[rows, second],
    }

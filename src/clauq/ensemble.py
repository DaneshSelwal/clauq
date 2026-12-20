"""Uncertainty summaries for ensembles and posterior draws."""

import numpy as np
from scipy.special import entr

from .conformal import probabilities


def credal_sets(lower, upper, *, check=True):
    """Retain every label whose upper bound reaches the largest lower bound.

    With check=False the bounds need not form a feasible credal set (as with
    CREDIT's learned bounds); upper is first raised to at least lower.
    """
    lo, hi = np.asarray(lower, float), np.asarray(upper, float)
    if not check:
        if lo.ndim != 2 or lo.shape != hi.shape or not np.isfinite([lo, hi]).all():
            raise ValueError("Expected finite bound matrices of equal shape")
        return np.maximum(hi, lo) >= lo.max(1, keepdims=True)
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


def credit_targets(draws):
    """CREDIT distillation targets from member probabilities (members, samples, classes).

    p_star is the member mean, p_low the member minimum, delta_p the spread
    (maximum minus minimum) and au the mean member entropy divided by log(classes),
    as in the study's stage 04 notebook.
    """
    p = probabilities(draws, 3)
    clipped = np.clip(p, 1e-12, 1.0)
    au = -(p * np.log(clipped)).sum(-1).mean(0) / np.log(p.shape[-1])
    return {
        "p_star": p.mean(0),
        "p_low": p.min(0),
        "delta_p": p.max(0) - p.min(0),
        "au": np.clip(au, 0, 1)[:, None],
    }


def credit_uncertainty(p_star, p_low, delta_p, au):
    """Uncertainty and credal sets from CREDIT outputs.

    total is the entropy of p_star over log(classes); aleatoric is the predicted
    member entropy capped at total; epistemic is the remainder. The credal bounds are
    lower = p_low and upper = min(1, p_low + delta_p); sets use interval dominance.
    """
    p = np.clip(np.asarray(p_star, float), 1e-12, 1.0)
    if p.ndim != 2:
        raise ValueError("p_star must be (samples, classes)")
    total = -(p * np.log(p)).sum(-1) / np.log(p.shape[1])
    aleatoric = np.minimum(np.asarray(au, float).reshape(-1), total)
    lower = np.clip(np.asarray(p_low, float), 0, 1)
    upper = np.clip(lower + np.asarray(delta_p, float), 0, 1)
    return {
        "total": total,
        "aleatoric": aleatoric,
        "epistemic": total - aleatoric,
        "lower": lower,
        "upper": upper,
        "sets": credal_sets(lower, upper, check=False),
    }

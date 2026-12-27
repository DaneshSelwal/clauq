"""Flip rate: how often a stochastic draw changes the predicted class."""

import numpy as np

from .._validation import probabilities


def flip_rate(draws, threshold=0.05):
    """Per-sample instability of the top label across stochastic draws.

    draws has shape (draws, samples, classes), for example from
    :meth:`clauq.models.dapm.DAPM.sample`. The predicted class is the argmax of the mean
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

"""CREDIT: distillation targets and the uncertainty of a distilled student."""

import numpy as np

from .._validation import probabilities
from .credal import credal_sets

# How a CREDIT student gives its bounds, see clauq.models.training.credit_student.
CREDIT_BOUNDS = ("separate", "around_mean")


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

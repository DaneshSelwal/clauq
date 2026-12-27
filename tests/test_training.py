"""Training recipes of the study (TensorFlow)."""

import numpy as np
import pytest

pytest.importorskip("tensorflow")


def test_study_training_recipes_run():
    from clauq.ensemble import credit_targets
    from clauq.models.training import (
        credit_predict,
        member_probabilities,
        train_backbone,
        train_credit,
        train_ensemble,
    )

    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 64)
    x = rng.normal(0, 0.3, (64, 9, 9, 3)).astype("float32")
    x[..., 0] += y[:, None, None]
    val = (x[:16], y[:16])
    for name in ("AlexNet", "GFNet"):
        model = train_backbone(name, x, y, val, 3, epochs=2, batch_size=32)
        assert model.predict(x[:4], verbose=0).shape == (4, 3)
    members = train_ensemble("GFNet", x, y, val, 3, members=2, epochs=1, batch_size=32)
    draws = member_probabilities(members, x)
    assert draws.shape == (2, 64, 3)
    student = train_credit(
        "GFNet",
        x,
        credit_targets(draws),
        (x[:16], credit_targets(draws[:, :16])),
        3,
        epochs=1,
        batch_size=32,
        learning_rate=1e-4,
    )
    lr = student.optimizer.learning_rate
    assert float(lr.numpy() if hasattr(lr, "numpy") else lr) == pytest.approx(1e-4)
    out = credit_predict(student, x[:5])
    assert out["p_star"].shape == (5, 3) and out["au"].shape == (5, 1)


def test_credit_learning_rates_follow_the_study_notebooks():
    from clauq.models.training import CREDIT_LEARNING_RATE, LEARNING_RATE

    # Stage 04 notebooks: Indian Pines and Pavia University 1e-4, the other eight 3e-4.
    assert LEARNING_RATE == 3e-4
    assert CREDIT_LEARNING_RATE == {"indian_pines": 1e-4, "pavia_university": 1e-4}

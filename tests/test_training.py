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


def test_credit_bounds_around_mean_cannot_contradict_the_prediction(tmp_path):
    from tensorflow import keras

    from clauq.ensemble import credit_targets, credit_uncertainty
    from clauq.models.training import credit_predict, credit_student, train_credit

    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, (48, 9, 9, 3)).astype("float32")
    targets = credit_targets(rng.dirichlet(np.ones(4) / 4, (3, 48)))
    path = tmp_path / "student.keras"
    student = train_credit(
        "GFNet",
        x,
        targets,
        (x[:16], {k: v[:16] for k, v in targets.items()}),
        4,
        epochs=2,
        batch_size=16,
        checkpoint=path,
        bounds="around_mean",
    )
    out = credit_predict(student, x)
    assert set(out) == {"p_star", "p_low", "delta_p", "au"}
    high = out["p_low"] + out["delta_p"]
    assert (out["p_low"] >= 0).all() and (high <= 1 + 1e-6).all()
    assert (out["p_low"] <= out["p_star"] + 1e-6).all()
    assert (out["p_star"] <= high + 1e-6).all()
    sets = credit_uncertainty(**out)["sets"]
    assert sets[np.arange(48), out["p_star"].argmax(1)].all()

    again = credit_predict(keras.models.load_model(path), x)
    for k, v in out.items():
        np.testing.assert_allclose(again[k], v, atol=1e-6)
    with pytest.raises(ValueError, match="bounds"):
        credit_student("GFNet", (9, 9, 3), 4, bounds="other")


def test_credit_bounds_do_not_train_the_class_probabilities():
    import tensorflow as tf

    from clauq.models.training import BoundAroundMean

    p, share = tf.constant([[0.2, 0.8]]), tf.constant([[0.5, 0.25]])
    for upper, expected in ((False, [[0.1, 0.2]]), (True, [[0.6, 0.85]])):
        with tf.GradientTape() as tape:
            tape.watch([p, share])
            bound = BoundAroundMean(upper=upper)([p, share])
        np.testing.assert_allclose(bound, expected, atol=1e-6)
        to_p, to_share = tape.gradient(bound, [p, share])
        assert to_p is None and np.all(to_share.numpy() > 0)


def test_credit_learning_rates_follow_the_study_notebooks():
    from clauq.models.training import CREDIT_LEARNING_RATE, LEARNING_RATE

    # Stage 04 notebooks: Indian Pines and Pavia University 1e-4, the other eight 3e-4.
    assert LEARNING_RATE == 3e-4
    assert CREDIT_LEARNING_RATE == {"indian_pines": 1e-4, "pavia_university": 1e-4}

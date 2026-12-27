"""DAPM training, sampling and storage (TensorFlow)."""

import numpy as np
import pytest

pytest.importorskip("tensorflow")


def test_dapm_trains_saves_loads_and_samples(tmp_path):
    from tensorflow import keras

    from clauq import available_methods
    from clauq.ensemble import flip_rate
    from clauq.models.dapm import DAPM

    rng = np.random.default_rng(0)
    k, bands = 3, 4
    y = rng.integers(0, k, 96)
    x = rng.normal(0, 0.3, (96, 5, 5, bands)).astype("float32")
    x[..., 0] += y[:, None, None]
    target = rng.normal(0, 0.3, (64, 5, 5, bands)).astype("float32")
    inp = keras.Input((5, 5, bands))
    h = keras.layers.Dense(6, activation="relu")(keras.layers.Flatten()(inp))
    backbone = keras.Model(inp, keras.layers.Dense(k, activation="softmax")(h))
    small = {
        "latent_dim": 4,
        "decoder_hidden_dim": 8,
        "classifier_hidden_dim": 8,
        "discriminator_hidden_dim": 8,
        "diffusion_hidden_dim": 8,
        "diffusion_T": 5,
    }
    model = DAPM(backbone, k, **small).fit(
        x,
        y,
        target,
        validation=(x[:16], y[:16]),
        target_validation=target[:16],
        stage1_epochs=2,
        stage2_epochs=2,
        batch_size=32,
        verbose=False,
    )
    assert len(model.history_["stage1"]) == 2 and len(model.history_["stage2"]) == 2
    p = model.predict_proba(x)
    assert p.shape == (96, k)
    np.testing.assert_allclose(p.sum(1), 1)
    assert model.transform(x).shape == (96, 4)
    draws = model.sample(x[:7], 3, seed=1, chunk=4)
    assert draws.shape == (3, 7, k)
    np.testing.assert_allclose(draws.sum(-1), 1, atol=1e-5)
    np.testing.assert_array_equal(draws, model.sample(x[:7], 3, seed=1, chunk=4))
    model.save(tmp_path, "toy")
    again = DAPM.load(backbone, tmp_path, "toy")
    np.testing.assert_allclose(again.predict_proba(x), p, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        again.sample(x[:7], 3, seed=1, chunk=4), draws, atol=1e-5
    )
    with pytest.raises(ValueError):
        DAPM(backbone, k, unknown=1)

    # DAPM follows the shared rule, without prediction sets.
    assert available_methods()["dapm"] is DAPM
    result = model.predict_result(x[:7], n_samples=3, seed=1)
    np.testing.assert_array_equal(result.probabilities, model.predict_proba(x[:7]))
    np.testing.assert_array_equal(result.prediction, model.predict(x[:7]))
    np.testing.assert_array_equal(
        result.uncertainty["flip_rate"],
        flip_rate(model.sample(x[:7], 3, seed=1))["flip_rate"],
    )
    assert result.sets is None
    with pytest.raises(NotImplementedError):
        model.predict_set(x[:7])

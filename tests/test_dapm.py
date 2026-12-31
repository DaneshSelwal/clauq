"""DAPM training, sampling and storage (TensorFlow)."""

import numpy as np
import pytest

pytest.importorskip("tensorflow")


def test_large_features_do_not_overflow(tmp_path):
    import json

    from tensorflow import keras

    from clauq.models.dapm import DAPM

    rng = np.random.default_rng(0)
    y = np.arange(192) % 3
    x = rng.normal(0, 0.3, (192, 5, 5, 4)).astype("float32")
    x[..., 0] += 2 * y[:, None, None]
    inp = keras.Input((5, 5, 4))
    keras.utils.set_random_seed(0)
    h = keras.layers.Rescaling(1000.0)(keras.layers.Flatten()(inp))
    h = keras.layers.Dense(16, activation="relu")(h)
    backbone = keras.Model(inp, keras.layers.Dense(3, activation="softmax")(h))
    fit = {"stage1_epochs": 3, "stage2_epochs": 1, "batch_size": 32, "verbose": False}

    with pytest.raises(FloatingPointError, match="stage 1: the loss is not finite"):
        DAPM(backbone, 3, max_logvar=None).fit(x, y, x, **fit)

    model = DAPM(backbone, 3).fit(x, y, x, **fit)
    assert "max_logvar" in model.get_params(deep=False) and repr(model)
    for rows in model.history_.values():
        assert np.isfinite([list(row.values()) for row in rows]).all()
    logvar = model.encoder(1e3 * rng.random((8, 16), dtype="float32"))[1].numpy()
    assert logvar.max() <= 10
    assert np.isfinite(model.sample(x[:4], 2, seed=0)).all()

    # A model saved before there was a limit is loaded without one.
    model.save(tmp_path, "new")
    assert DAPM.load(backbone, tmp_path, "new").config["max_logvar"] == 10
    config = json.loads((tmp_path / "new_dapm_full_config.json").read_text())
    del config["max_logvar"]
    old = DAPM.load(backbone, tmp_path, "new", config=config)
    assert old.config["max_logvar"] is None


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

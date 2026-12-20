import numpy as np
import pytest

from clauq.benchmark import clustered_sets
from clauq.ensemble import flip_rate


def test_flip_rate_counts_draws_that_change_the_top_label():
    draws = np.array(
        [
            [[0.7, 0.3], [0.5, 0.5]],
            [[0.6, 0.4], [0.2, 0.8]],
            [[0.4, 0.6], [0.3, 0.7]],
            [[0.8, 0.2], [0.1, 0.9]],
        ]
    )
    f = flip_rate(draws, threshold=0.2)
    np.testing.assert_array_equal(f["prediction"], [0, 1])
    np.testing.assert_allclose(f["flip_rate"], [0.25, 0.25])
    np.testing.assert_array_equal(f["uncertain"], [True, True])
    np.testing.assert_allclose(f["gap"], [0.25, 0.45])
    assert not flip_rate(draws, threshold=0.25)["uncertain"].any()
    with pytest.raises(ValueError):
        flip_rate(draws[0])


def test_clustered_sets_with_features_groups_by_embedding():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(4), 50)
    p = rng.dirichlet(np.ones(4), len(y))
    # Classes 0,1 and 2,3 share an embedding cluster.
    emb = np.where(y[:, None] < 2, 0.0, 10.0) + rng.normal(0, 0.1, (len(y), 3))
    test = rng.dirichlet(np.ones(4), 30)
    a = clustered_sets(p, y, test, 0.1, clusters=2, features=emb)
    # Same thresholds as Mondrian calibration on the grouping {0,1} / {2,3}
    order = np.random.default_rng(0).permutation(len(y))
    hold = order[len(y) // 2 :]
    from clauq.conformal import conformal_sets

    for groups in ([0, 0, 1, 1], [1, 1, 0, 0]):
        b = conformal_sets(p[hold], y[hold], test, 0.1, groups=np.array(groups))
        if (a == b).all():
            break
    else:
        raise AssertionError("Feature clusters were not used")
    with pytest.raises(ValueError):
        clustered_sets(p, y, test, features=emb[:-1])


def test_dapm_trains_saves_loads_and_samples(tmp_path):
    pytest.importorskip("tensorflow")
    from tensorflow import keras

    from clauq.dapm import DAPM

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

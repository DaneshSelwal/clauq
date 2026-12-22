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


def test_credit_targets_and_uncertainty():
    from clauq.ensemble import credit_targets, credit_uncertainty, ensemble_report

    rng = np.random.default_rng(3)
    draws = rng.dirichlet(np.ones(4), (5, 20))
    t = credit_targets(draws)
    np.testing.assert_allclose(t["p_star"], draws.mean(0))
    np.testing.assert_allclose(t["p_low"] + t["delta_p"], draws.max(0))
    report = ensemble_report(draws)
    np.testing.assert_allclose(t["au"][:, 0], report["aleatoric"], atol=1e-9)
    u = credit_uncertainty(t["p_star"], t["p_low"], t["delta_p"], t["au"])
    np.testing.assert_allclose(u["total"], report["total"], atol=1e-9)
    np.testing.assert_allclose(u["epistemic"], report["epistemic"], atol=1e-9)
    np.testing.assert_array_equal(u["sets"], report["sets"])
    # Learned bounds need not be feasible; unchecked sets still keep the top lower bound.
    lo = np.array([[0.6, 0.5, 0.1]])
    hi = np.array([[0.55, 0.9, 0.2]])
    np.testing.assert_array_equal(
        credit_uncertainty(lo, lo, hi - lo, [0.1])["sets"], [[True, True, False]]
    )


def test_study_training_recipes_run():
    pytest.importorskip("tensorflow")
    from clauq.ensemble import credit_targets
    from clauq.training import (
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
    pytest.importorskip("tensorflow")
    from clauq.training import CREDIT_LEARNING_RATE, LEARNING_RATE

    # Stage 04 notebooks: Indian Pines and Pavia University 1e-4, the other eight 3e-4.
    assert LEARNING_RATE == 3e-4
    assert CREDIT_LEARNING_RATE == {"indian_pines": 1e-4, "pavia_university": 1e-4}


def test_smooth_probabilities_matches_the_study_loop():
    from clauq.spatial import smooth_probabilities

    rng = np.random.default_rng(1)
    p = rng.dirichlet(np.ones(3), (4, 5))
    out = smooth_probabilities(p, window=3, strength=0.5)
    ref = p.copy()
    for r in range(4):
        for c in range(5):
            nb = [
                p[r + dr, c + dc]
                for dr in (-1, 0, 1)
                for dc in (-1, 0, 1)
                if (dr or dc) and 0 <= r + dr < 4 and 0 <= c + dc < 5
            ]
            ref[r, c] = 0.5 * p[r, c] + 0.5 * np.mean(nb, axis=0)
    ref /= ref.sum(-1, keepdims=True)
    np.testing.assert_allclose(out, ref)
    np.testing.assert_allclose(smooth_probabilities(np.stack([p, p]))[1], ref)
    sharp = np.zeros((64, 64, 8))
    sharp[..., 0] = 1.0
    sharp[::3, ::5] = np.eye(8)[3]
    assert (smooth_probabilities(sharp, window=9) >= 0).all()


def test_multicp_raps_scores_match_the_reference_formula():
    from clauq.conformal import scores

    rng = np.random.default_rng(2)
    p = rng.dirichlet(np.ones(6), 50)
    u = np.random.default_rng(7).random((50, 1))
    got = scores(
        p,
        "raps",
        penalty=0.05,
        k_reg=5,
        rng=np.random.default_rng(7),
        penalty_offset=True,
    )
    order = np.argsort(-p, axis=1, kind="stable")
    srt = np.take_along_axis(p, order, 1) + np.array([0] * 5 + [0.05])
    ref = srt.cumsum(1) - (1 - u) * srt
    np.testing.assert_allclose(got, np.take_along_axis(ref, np.argsort(order, 1), 1))


def test_multi_cp_study_protocol_keeps_coverage():
    from clauq.conformal import multi_cp

    rng = np.random.default_rng(4)
    heads, n, k = 3, 600, 5
    base = rng.dirichlet(np.ones(k) * 0.7, 2 * n)
    y = np.array([rng.choice(k, p=q) for q in base])
    draws = np.stack(
        [0.8 * base + 0.2 * rng.dirichlet(np.ones(k), 2 * n) for _ in range(heads)]
    )
    sets = multi_cp(
        draws[:, :n],
        y[:n],
        draws[:, n:],
        0.1,
        decimals=4,
        holdout=0.05,
        method="saps",
        weight=0.3,
        random_state=0,
    )
    assert sets.shape == (n, k)
    assert sets[np.arange(n), y[n:]].mean() >= 0.85


def test_multihead_models_build_and_return_head_stacks():
    pytest.importorskip("tensorflow")
    from clauq.multihead import build_multihead, head_probabilities, load_multihead

    x = np.random.default_rng(0).random((4, 9, 9, 3)).astype("float32")
    for name in ("AlexNet", "GFNet", "ViT"):
        model = build_multihead(name, (9, 9, 3), 5, heads=3)
        p = head_probabilities(model, x)
        assert p.shape == (3, 4, 5)
        np.testing.assert_allclose(p.sum(-1), 1, atol=1e-5)
    import tempfile
    from pathlib import Path

    path = Path(tempfile.mkdtemp()) / "vit.keras"
    model.save(path)
    np.testing.assert_allclose(
        head_probabilities(load_multihead(path), x), p, atol=1e-5
    )

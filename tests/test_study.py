import numpy as np
import pytest

from clauq.conformal import conformal_sets, rc3p_sets
from clauq.scene import evaluate_scene
from clauq.spatial import predict_scene, sacp_scores


def test_rc3p_only_uses_calibration():
    a = np.tile([[0.8, 0.2], [0.2, 0.8]], (150, 1))
    y = a.argmax(1)
    x = np.array([[0.81, 0.19], [0.5, 0.5], [0.1, 0.9]])
    mask = rc3p_sets(a, y, x)
    np.testing.assert_array_equal(mask, [[1, 0], [0, 0], [0, 1]])
    assert rc3p_sets(a[:2], [0, 0], x)[:, 1].all()
    np.testing.assert_array_equal(mask[:1], conformal_sets(a, y, x[:1], 0.05, "rc3p"))


def test_nearest_edge_randomized_aps():
    p = np.tile([0.8, 0.2], (3, 4, 1))
    u = np.random.default_rng(42).random((3, 4))
    raw = np.stack([0.8 * u, 0.8 + 0.2 * u], axis=-1)
    padded = np.pad(raw, ((1, 1), (1, 1), (0, 0)), mode="edge")
    expected = 0.5 * raw[0, 0] + 0.5 * (padded[:3, :3].sum((0, 1)) - raw[0, 0]) / 8
    np.testing.assert_allclose(sacp_scores(p)[0, 0], expected)
    y = np.ones((3, 4), int)
    c = np.indices(y.shape)[0] == 0
    maps, rep = evaluate_scene(
        p, y, c, ~c, method="sacp", class_conditional=True, alpha=0.4
    )
    assert maps["sets"][:, :, 1].all()
    assert rep["prediction_sets"]["class_coverage"][1] is None


def test_custom_patch_batches():
    image = np.arange(20).reshape(4, 5, 1) / 20

    def predict(b):
        x = b[:, 1, 1, 0]
        return np.stack((x, 1 - x), axis=1)

    p = predict_scene(predict, image, patch_size=3, batch_size=7)
    np.testing.assert_allclose(p[:, :, 0], image[:, :, 0])
    with pytest.raises(ValueError):
        predict_scene(lambda b: [[0.2, 0.8]], image)


@pytest.mark.parametrize(
    "name,options",
    [
        ("AlexNet", {"cfg": {"conv_filters": [4] * 5, "dense_units": [8] * 4}}),
        ("GFNet", {"num_blocks": 1, "hidden_dim": 8}),
        (
            "ViT",
            {"projection_dim": 8, "transformer_layers": 4, "head_units": (8, 8, 8, 8)},
        ),
    ],
)
def test_model_restore(tmp_path, name, options):
    pytest.importorskip("tensorflow")
    from clauq.models import build_model

    model = build_model(name, (9, 9, 6), 7, **options)
    path = tmp_path / "model.keras"
    model.save(path)
    restored = build_model(name, (9, 9, 6), 7, weights=path, **options)
    x = np.ones((2, 9, 9, 6), np.float32)
    np.testing.assert_allclose(restored(x), model(x))
    np.testing.assert_allclose(restored(x).numpy().sum(1), 1, atol=1e-6)


def test_flattened_estimator_matches_callable():
    class PatchClassifier:
        def predict_proba(self, x):
            assert x.shape[1] == 18
            return x[:, 8:10]

    x = np.linspace(0, 1, 30).reshape(5, 6)
    image = np.stack([x, 1 - x], axis=-1)
    flat = predict_scene(PatchClassifier(), image, patch_size=3, batch_size=4)
    direct = predict_scene(lambda b: b[:, 1, 1], image, patch_size=3)
    np.testing.assert_array_equal(flat, direct)
    np.testing.assert_allclose(flat, image)

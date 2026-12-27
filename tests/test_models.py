"""Study backbones and multi-head models (TensorFlow)."""

import numpy as np
import pytest

pytest.importorskip("tensorflow")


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
    from clauq.models import build_model

    model = build_model(name, (9, 9, 6), 7, **options)
    path = tmp_path / "model.keras"
    model.save(path)
    restored = build_model(name, (9, 9, 6), 7, weights=path, **options)
    x = np.ones((2, 9, 9, 6), np.float32)
    np.testing.assert_allclose(restored(x), model(x))
    np.testing.assert_allclose(restored(x).numpy().sum(1), 1, atol=1e-6)


def test_multihead_models_build_and_return_head_stacks():
    from clauq.models.multihead import (
        build_multihead,
        head_probabilities,
        load_multihead,
    )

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

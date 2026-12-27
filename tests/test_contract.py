"""Every registered method follows the rule of clauq.UncertaintyMethod.

The tests run over :func:`clauq.available_methods`, so a new method is checked without
adding it here. Only a new kind of input needs an entry in ``example``.
"""

import copy
import inspect
import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression

import clauq._base as base
from clauq import (
    CalibratedMethod,
    UncertaintyMethod,
    UncertaintyResult,
    available_methods,
    get_method,
)
from clauq.ensemble import credit_targets

K = 4
# DAPM needs TensorFlow and is checked in test_dapm.py.
METHODS = sorted(set(available_methods()) - set(available_methods("patches")))


def example(kind):
    """Return (fit inputs, labels, prediction inputs, sample shape) for an input kind."""
    rng = np.random.default_rng(0)
    y = np.arange(80) % K
    if kind == "probabilities":
        return rng.dirichlet(np.ones(K), 80), y, rng.dirichlet(np.ones(K), 12), (12,)
    if kind in ("heads", "draws"):
        cal, test = (rng.dirichlet(np.ones(K), (3, n)) for n in (80, 12))
        return cal, y, test, (12,)
    if kind == "credit":
        cal, test = (rng.dirichlet(np.ones(K), (3, n)) for n in (80, 12))
        return credit_targets(cal), y, credit_targets(test), (12,)
    if kind == "scene":
        p = rng.dirichlet(np.ones(K), (9, 10))
        labels = 1 + rng.integers(0, K, (9, 10))
        labels[::2] = 0
        return p, labels, p, (9, 10)
    if kind == "features":
        return rng.normal(size=(80, 3)) + y[:, None], y, rng.normal(size=(12, 3)), (12,)
    raise AssertionError(f"Add an example for input {kind!r}")


def build(cls):
    if "estimator" in inspect.signature(cls).parameters:
        return cls(LogisticRegression())
    return cls()


def assert_same(a, b):
    assert type(a) is type(b)
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_same(a[k], b[k])
    else:
        np.testing.assert_array_equal(a, b)


def test_the_study_methods_are_registered():
    assert set(METHODS) >= {
        "aps",
        "class_conditional",
        "clustered",
        "credit",
        "ensemble",
        "flip_rate",
        "lac",
        "multi_cp",
        "raps",
        "rc3p",
        "sacp",
        "saps",
        "smoothed",
        "split_classifier",
    }


@pytest.mark.parametrize("name", METHODS)
def test_method_follows_the_rule(name):
    cls = available_methods()[name]
    assert issubclass(cls, UncertaintyMethod) and cls.__doc__
    x, y, new, shape = example(cls.input)
    inputs = copy.deepcopy((x, y, new))
    model = build(cls)
    params = model.get_params(deep=False)

    with pytest.raises(NotFittedError):
        model.predict_result(new)
    assert model.fit(x, y) is model
    assert model.get_params(deep=False) == params
    assert len(model.classes_) == K

    p = model.predict_proba(new)
    assert p.shape == (*shape, K)
    np.testing.assert_allclose(p.sum(-1), 1, atol=1e-6)
    label = model.predict(new)
    assert label.shape == shape and np.isin(label, model.classes_).all()

    r = model.predict_result(new, alpha=0.2)
    assert isinstance(r, UncertaintyResult)
    assert r.method == name and r.alpha == 0.2
    np.testing.assert_array_equal(r.prediction, label)
    np.testing.assert_array_equal(r.probabilities, p)
    assert r.uncertainty
    for value in r.uncertainty.values():
        assert np.shape(value) == shape
    if cls.gives_sets:
        assert r.sets.dtype == bool and r.sets.shape == p.shape
        np.testing.assert_array_equal(model.predict_set(new, alpha=0.2), r.sets)
    else:
        assert r.sets is None
        with pytest.raises(NotImplementedError):
            model.predict_set(new)

    for alpha in (0, 1, -0.1, float("nan")):
        with pytest.raises(ValueError):
            model.predict_result(new, alpha=alpha)
    # Nothing is written to the inputs.
    for before, after in zip(inputs, (x, y, new)):
        assert_same(before, after)


@pytest.mark.parametrize("name", METHODS)
def test_method_can_be_cloned_and_pickled(name):
    cls = available_methods()[name]
    x, y, new, _ = example(cls.input)
    model = build(cls)
    if "random_state" in model.get_params():
        model.set_params(random_state=3)
    expected = clone(model).fit(x, y).predict_result(new)
    fitted = model.fit(x, y)
    for other in (fitted, fitted, pickle.loads(pickle.dumps(fitted))):
        r = other.predict_result(new)
        np.testing.assert_array_equal(r.sets, expected.sets)
        assert_same(r.uncertainty, expected.uncertainty)


@pytest.mark.parametrize("name", METHODS)
def test_smaller_alpha_never_shrinks_the_sets(name):
    cls = available_methods()[name]
    if not cls.gives_sets or name == "rc3p":  # RC3P also changes its rank limits.
        return
    x, y, new, _ = example(cls.input)
    model = build(cls).fit(x, y)
    wide, narrow = model.predict_set(new, 0.05), model.predict_set(new, 0.4)
    assert (wide >= narrow).all()


@pytest.fixture
def registry():
    before = dict(base._REGISTRY)
    yield base._REGISTRY
    base._REGISTRY.clear()
    base._REGISTRY.update(before)


def test_a_new_method_needs_only_one_class(registry, tmp_path):
    from clauq.pipeline import RunConfig, compare, run_pipeline

    class TopLabel(CalibratedMethod):
        """Return only the most probable label."""

        name = "top_label"

        def __init__(self, *, extra=0):
            self.extra = extra

        def compute_sets(self, cal, y_cal, test, alpha):
            rank = np.argsort(np.argsort(-test, axis=1), axis=1)
            return rank <= self.extra

    assert available_methods()["top_label"] is TopLabel
    test_method_follows_the_rule("top_label")

    x, y, new, _ = example("probabilities")
    assert get_method("top_label", extra=1).fit(x, y).predict_set(new).sum() == 24
    report = compare(x, y, new, y[:12], methods=("lac", "top_label"))
    assert report["methods"]["top_label"]["mean_size"] == 1
    path = tmp_path / "run.npz"
    np.savez(path, cal=x, y_cal=y, test=new, y_test=y[:12])
    config = RunConfig(path, method="top_label", params={"extra": 2})
    assert run_pipeline(config)["mean_size"] == 3


def test_registration_rejects_mistakes(registry):
    with pytest.raises(ValueError, match="already used"):

        class Other(CalibratedMethod):
            name = "lac"

    with pytest.raises(TypeError, match="input"):

        class NoInput(UncertaintyMethod):
            name = "no_input"

    with pytest.raises(TypeError, match="abstract"):

        class Incomplete(CalibratedMethod):
            name = "incomplete"

        Incomplete()
    with pytest.raises(ValueError, match="Unknown method"):
        get_method("nothing")


def test_calibrated_methods_check_their_input():
    x, y, new, _ = example("probabilities")
    with pytest.raises(ValueError):
        get_method("lac").fit(x * 2, y)
    with pytest.raises(ValueError):
        get_method("lac").fit(x, y + 1)
    with pytest.raises(ValueError, match="class columns"):
        get_method("lac").fit(x, y).predict_set([[0.5, 0.5]])
    with pytest.raises(ValueError):
        get_method("multi_cp").fit(x, y)


def test_scene_methods_match_evaluate_scene():
    from clauq.spatial import evaluate_scene

    rng = np.random.default_rng(5)
    p = rng.dirichlet(np.ones(3), (21, 15))
    y = rng.integers(1, 4, p.shape[:2])
    cal = rng.random(y.shape) < 0.4
    for method, model in (
        ("sacp", get_method("sacp", seed=4)),
        ("raps", get_method("smoothed", score="raps", tile_rows=4)),
    ):
        maps, _ = evaluate_scene(p, y, cal, ~cal, method=method, seed=4, alpha=0.1)
        r = model.fit(p, np.where(cal, y, 0)).predict_result(p, 0.1)
        np.testing.assert_array_equal(r.sets, maps["sets"])
        np.testing.assert_array_equal(r.prediction, maps["prediction"])
        np.testing.assert_array_equal(r.uncertainty["uncertain"], maps["uncertain"])
    with pytest.raises(ValueError, match="label map"):
        get_method("sacp").fit(p, np.zeros_like(y))

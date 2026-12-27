"""Version and the import paths kept from clauq 0.2."""

import importlib
import subprocess
import sys

import pytest

import clauq

MOVED = {
    "benchmark": {
        "compare": "clauq.pipeline",
        "clustered_sets": "clauq.conformal",
    },
    "scene": {"evaluate_scene": "clauq.spatial", "main": "clauq.spatial.scene"},
}
MOVED_TENSORFLOW = {
    "training": ("train_backbone", "train_credit", "CREDIT_LEARNING_RATE"),
    "multihead": ("build_multihead", "CUSTOM_OBJECTS"),
    "dapm": ("DAPM", "DEFAULTS"),
}


def test_version_is_exposed():
    from clauq._version import __version__

    assert clauq.__version__ == __version__
    assert __version__.count(".") == 2


def old_import(name):
    sys.modules.pop(f"clauq.{name}", None)
    with pytest.warns(DeprecationWarning, match=f"clauq.{name} has moved"):
        return importlib.import_module(f"clauq.{name}")


@pytest.mark.parametrize("module", MOVED)
def test_moved_modules_still_import_and_warn(module):
    old = old_import(module)
    for name, new in MOVED[module].items():
        assert getattr(old, name) is getattr(importlib.import_module(new), name)


@pytest.mark.parametrize("module", MOVED_TENSORFLOW)
def test_moved_tensorflow_modules_still_import_and_warn(module):
    pytest.importorskip("tensorflow")
    old = old_import(module)
    new = importlib.import_module(f"clauq.models.{module}")
    for name in MOVED_TENSORFLOW[module]:
        assert getattr(old, name) is getattr(new, name)


def test_names_loaded_on_first_use_are_all_there():
    names = {}
    exec("from clauq import *", names)  # noqa: S102
    assert set(clauq.__all__) <= set(names) and set(clauq.__all__) <= set(dir(clauq))
    with pytest.raises(AttributeError, match="nothing"):
        clauq.nothing  # noqa: B018


def test_import_is_light_and_does_not_load_tensorflow():
    code = (
        "import sys, clauq; assert 'sklearn' not in sys.modules; "
        "clauq.available_methods(); clauq.pipeline.compare; "
        "assert 'tensorflow' not in sys.modules"
    )
    subprocess.run(
        [sys.executable, "-W", "error::DeprecationWarning:clauq", "-c", code],
        check=True,
    )

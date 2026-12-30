"""One saved split, and the comparison table on it."""

import json

import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from clauq import get_method
from clauq.metrics import set_report
from clauq.pipeline import LabelSplit, compare, load_split, split_labels

SETS = ("train", "validation", "calibration", "test")


@pytest.fixture
def labels():
    rng = np.random.default_rng(5)
    return rng.choice(5, size=(41, 37), p=[0.3, 0.4, 0.15, 0.1, 0.05])


@pytest.fixture
def scene(labels):
    p = np.random.default_rng(6).dirichlet(np.ones(4) * 0.3, labels.shape)
    p[labels > 0] = p[labels > 0] / 2 + np.eye(4)[labels[labels > 0] - 1] / 2
    return p


def test_split_follows_the_two_step_rule_of_the_study(labels):
    y = labels.ravel()
    where = np.flatnonzero(y)
    options = {"random_state": 42}
    fit, pool = train_test_split(where, train_size=0.75, stratify=y[where], **options)
    train, val = train_test_split(fit, test_size=0.20, stratify=y[fit], **options)
    cal, test = train_test_split(pool, test_size=0.5, stratify=y[pool], **options)
    by_share = split_labels(labels)
    counts = [len(s) for s in (train, val, cal, test)]
    by_count = split_labels(labels, sizes=counts)
    for name, expected in zip(SETS, (train, val, cal, test), strict=True):
        np.testing.assert_array_equal(getattr(by_share, name), expected)
        np.testing.assert_array_equal(getattr(by_count, name), expected)
    assert by_share.checksum == by_count.checksum


@pytest.mark.parametrize(
    "n,counts",
    [(17239, (10343, 2586, 2155, 2155)), (53893, (32335, 8084, 6737, 6737))],
)
def test_default_sizes_of_the_study(n, counts):
    split = split_labels(np.arange(n) % 7, unlabelled=None)
    assert tuple(split.sizes.values()) == counts


def test_sets_are_disjoint_complete_and_stratified(labels):
    split = split_labels(labels, seed=3)
    np.testing.assert_array_equal(sum(split.masks.values()), labels != 0)
    share = np.bincount(split.y("train")) / split.sizes["train"]
    whole = np.bincount(labels[labels > 0] - 1) / (labels > 0).sum()
    np.testing.assert_allclose(share, whole, atol=0.005)
    for name in SETS:
        picked = split.take(labels, name)
        np.testing.assert_array_equal(split.classes[split.y(name)], picked)
        assert split.masks[name].sum() == split.sizes[name]
    assert split.checksum == split_labels(labels, seed=3).checksum
    assert split.checksum != split_labels(labels, seed=4).checksum


def test_the_unlabelled_value_can_be_chosen(labels):
    other = np.where(labels == 0, 255, labels - 1)
    split, same = split_labels(labels), split_labels(other, unlabelled=255)
    for name in SETS:
        np.testing.assert_array_equal(getattr(split, name), getattr(same, name))
        np.testing.assert_array_equal(split.y(name), same.y(name))
    full = split_labels(labels, unlabelled=None)
    assert sum(full.sizes.values()) == labels.size
    assert list(full.classes) == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("unlabelled", [0, None])
def test_save_and_load(labels, tmp_path, unlabelled):
    split = split_labels(labels, unlabelled=unlabelled)
    path = tmp_path / "split.saved"
    split.save(path)
    loaded = load_split(path, labels, checksum=split.checksum)
    assert loaded.checksum == split.checksum
    assert (loaded.seed, loaded.unlabelled) == (42, unlabelled)
    for name in ("labels", *SETS):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(split, name))


def test_loading_checks_the_labels_and_the_checksum(labels, tmp_path):
    path = tmp_path / "split.npz"
    split_labels(labels).save(path)
    changed = labels.copy()
    changed[tuple(np.argwhere(labels == 1)[0])] = 2
    for wrong in (changed, labels[:-1], labels.T):
        with pytest.raises(ValueError, match="other labels"):
            load_split(path, wrong)
    with pytest.raises(ValueError, match="another split"):
        load_split(path, checksum=split_labels(labels, seed=1).checksum)
    with pytest.raises(FileNotFoundError):
        load_split(tmp_path / "missing.npz")


def _swap(v):
    v["train"][0], v["test"][0] = v["test"][0], v["train"][0]


def _reorder(v):
    v["train"][[0, 1]] = v["train"][[1, 0]]


def _repeat(v):
    v["test"][0] = v["train"][0]


def _relabel(v):
    v["labels"][np.unravel_index(v["train"][0], v["labels"].shape)] = 9


def _lose(v):
    v["test"] = v["test"][1:]


def _reseed(v):
    v["seed"] = np.array(7)


def _drop(v):
    del v["test"]


@pytest.mark.parametrize(
    "change,message",
    [
        (_swap, "changed"),
        (_reorder, "changed"),
        (_relabel, "changed"),
        (_reseed, "changed"),
        (_repeat, "more than once"),
        (_lose, "exactly the labelled"),
        (_drop, "not a split file"),
    ],
)
def test_a_changed_file_is_refused(labels, tmp_path, change, message):
    path = tmp_path / "split.npz"
    split_labels(labels).save(path)
    with np.load(path) as data:
        values = {k: data[k] for k in data.files}
    change(values)
    np.savez(path, **values)
    with pytest.raises(ValueError, match=message):
        load_split(path)


def test_damaged_and_foreign_files_are_refused(labels, tmp_path):
    path = tmp_path / "split.npz"
    split_labels(labels).save(path)
    whole = path.read_bytes()
    middle = len(whole) // 2
    flipped = bytearray(whole)
    flipped[middle] ^= 255
    for content in (whole[:middle], bytes(flipped), b"", b"text"):
        path.write_bytes(content)
        with pytest.raises(ValueError, match="not a split file|changed"):
            load_split(path)
    np.savez(path, cal=np.ones(3))
    with pytest.raises(ValueError, match="not a split file"):
        load_split(path)
    with open(path, "wb") as file:
        np.save(file, np.ones(3))
    with pytest.raises(ValueError, match="not a split file"):
        load_split(path)


@pytest.mark.parametrize(
    "options,message",
    [
        ({"sizes": (0.5, 0.2, 0.2, 0.2)}, "add up to 1"),
        ({"sizes": (100, 10, 10, 10)}, "add up to 130"),
        ({"sizes": (0.6, 0.4, 0, 0)}, "four positive"),
        ({"sizes": (0.6, 0.2, 0.2)}, "four positive"),
        ({"seed": -1}, "seed"),
        ({"seed": None}, "seed"),
    ],
)
def test_wrong_options(labels, options, message):
    with pytest.raises(ValueError, match=message):
        split_labels(labels, **options)


def test_wrong_labels_and_sets(labels):
    with pytest.raises(ValueError, match="integer"):
        split_labels(labels.astype(float))
    split = split_labels(labels)
    with pytest.raises(ValueError, match="Unknown set"):
        split.y("evaluation")
    with pytest.raises(ValueError, match="axes"):
        split.take(np.ones(3), "test")
    with pytest.raises(ValueError, match="read-only"):
        split.train[0] = 1
    empty = np.array([], int)
    with pytest.raises(ValueError, match="non-empty"):
        LabelSplit(labels, split.train, empty, split.calibration, split.test, 42)


def test_table_on_one_split(labels, scene):
    split = split_labels(labels)
    cal, y_cal, test, y_test = split.held_out(scene)
    np.testing.assert_array_equal(test, scene.reshape(-1, 4)[split.test])
    names = ("lac", "aps", "raps", "saps", "class_conditional", "clustered", "rc3p")
    report = compare(*split.held_out(scene), alpha=0.2, methods=names, scene=scene)
    # The report is the one compare gave before it had a table.
    assert report == compare(cal, y_cal, test, y_test, 0.2, methods=names)
    assert json.loads(json.dumps(report)) == report
    rows = report.table()
    assert [r["method"] for r in rows] == list(names)
    for r in rows:
        m = get_method(r["method"]).fit(cal, y_cal)
        sets = m.predict_set(test, 0.2)
        expected = set_report(y_test, sets, alpha=0.2)
        assert report["methods"][r["method"]] == expected
        assert r["accuracy"] == (test.argmax(1) == y_test).mean()
        assert r["coverage"] == expected["coverage"]
        assert r["mean_set_size"] == expected["mean_size"]
        assert r["lowest_class_coverage"] == min(expected["class_coverage"])
        lowest = expected["class_coverage"][r["lowest_class"]]
        assert lowest == r["lowest_class_coverage"]
        size = sets.sum(1)
        assert (r["one"], r["none"]) == ((size == 1).sum(), (size == 0).sum())
        assert r["one"] + r["several"] + r["none"] == len(test)
        size = m.predict_set(scene.reshape(-1, 4), 0.2).sum(1)
        assert r["scene_several"] == (size > 1).sum()
        assert r["scene_one"] + r["scene_several"] + r["scene_none"] == labels.size


def test_table_without_scene_and_with_a_class_missing_from_the_test():
    p = np.tile([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]], (20, 1))
    y = p.argmax(1)
    row = compare(p, y, p, y, methods=("lac",)).table()[0]
    assert row["lowest_class"] in (0, 1)
    assert row["lowest_class_coverage"] == 1
    assert not any(k.startswith("scene_") for k in row)


def test_probabilities_need_one_column_per_class(labels, scene):
    with pytest.raises(ValueError, match="class columns"):
        split_labels(labels, unlabelled=None).held_out(scene)

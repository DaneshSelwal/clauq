"""One settings file from the data to the Excel file."""

import json
import sys

import numpy as np
import pytest

from clauq.conformal import conformal_sets
from clauq.metrics import set_report
from clauq.pipeline import PipelineConfig, load_split, main, run_pipeline
from clauq.pipeline.data import load_data, scale
from clauq.pipeline.store import StepMismatch

pd = pytest.importorskip("pandas")
openpyxl = pytest.importorskip("openpyxl")
yaml = pytest.importorskip("yaml")

FOREST = {"Forest": {"model": "RandomForestClassifier", "n_estimators": 20}}


@pytest.fixture
def scene(tmp_path):
    """A tiny image with three classes in bands, saved as MAT and NPY."""
    from scipy.io import savemat

    rng = np.random.default_rng(0)
    labels = np.repeat([1, 2, 3], 10)[:, None] * np.ones((30, 24), int)
    image = rng.normal(0, 0.6, (30, 24, 4)) + labels[..., None] * [1, -1, 0.5, 0]
    labels[:, ::4] = 0
    savemat(tmp_path / "scene.mat", {"image": image, "other": np.zeros(3)})
    np.save(tmp_path / "labels.npy", labels)
    return {
        "data": f"{tmp_path / 'scene.mat'}:image",
        "labels": str(tmp_path / "labels.npy"),
        "output_dir": str(tmp_path / "out"),
        "patch_size": 3,
    }


def test_settings_file_to_excel(scene, tmp_path, capsys):
    settings = {
        **scene,
        "class_names": {1: "Water", 2: "Forest"},
        "scaling": "percentile",
        "networks": FOREST,
        "models": ["baseline", "ensemble"],
        "members": 2,
        "alpha": 0.2,
        "methods": {
            "SplitCP": "lac",
            "RAPS": {"method": "raps", "penalty": 0.05},
            "SACP 3": {"method": "sacp", "window": 3},
            "Smoothed": {"method": "lac", "smooth": 3},
            "Ensemble": "ensemble",
            "Flips": "flip_rate",
        },
    }
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(settings, sort_keys=False))
    main([str(path)])
    assert "SACP 3" in capsys.readouterr().out
    out = tmp_path / "out"

    metrics = pd.read_csv(out / "metrics.csv", float_precision="round_trip")
    assert list(metrics.method) == list(settings["methods"])
    assert (metrics.status == "ok").all()
    # The same numbers as the functions, on the saved split and probabilities.
    split = load_split(out / "split.npz", np.load(scene["labels"]))
    with np.load(out / "steps/Forest/baseline/arrays.npz") as saved:
        p = saved["probabilities"].reshape(30, 24, 3)
    cal, y_cal, test, y_test = split.held_out(p)
    sets = conformal_sets(cal, y_cal, test, 0.2, "lac")
    report = set_report(y_test, sets, alpha=0.2)
    first = metrics.iloc[0]
    assert first.coverage == report["coverage"]
    assert first.lowest_class_coverage == min(report["class_coverage"])
    assert first.lowest_class in ("1 Water", "2 Forest", "3")
    assert first.one + first.several + first.none == split.sizes["test"]
    assert first.scene_one + first.scene_several + first.scene_none == 30 * 24

    book = openpyxl.load_workbook(out / "results.xlsx")
    names = ["settings", "split", "metrics", "accuracy", "class_coverage"]
    assert book.sheetnames == [*names, "confusion", "uncertainty", "notes"]
    cells = {r[1]: r[2] for r in book["settings"].iter_rows(values_only=True)}
    assert cells["checksum"] == split.checksum and cells["alpha"] == 0.2
    head, *rows = book["metrics"].iter_rows(values_only=True)
    assert "traceback" not in head and len(rows) == 6
    assert rows[0][head.index("coverage")] == first.coverage
    assert isinstance(rows[0][head.index("scene_one")], int)
    assert rows[5][head.index("scene_one")] is None  # flip_rate gives no sets
    text = pd.read_csv(out / "metrics.csv", dtype=str)
    assert text.scene_one[0].isdigit()
    head, *rows = book["class_coverage"].iter_rows(values_only=True)
    assert head == ("network", "model", "method", "1 Water", "2 Forest", "3")
    np.testing.assert_allclose(rows[0][3:], report["class_coverage"])
    *_, total = book["split"].iter_rows(values_only=True)
    assert total == ("all classes", *split.sizes.values(), sum(split.sizes.values()))
    accuracy = pd.read_csv(out / "accuracy.csv")
    assert list(accuracy.model)[1:] == [
        "ensemble",
        "ensemble member 1",
        "ensemble member 2",
    ]
    confusion = pd.read_csv(out / "confusion.csv")
    assert confusion.filter(like="predicted").to_numpy().sum() == 2 * len(y_test)
    assert (out / "maps/Forest_baseline.png").stat().st_size > 1000
    assert json.loads((out / "config.json").read_text())["versions"]["clauq"]


def test_run_continues_and_never_mixes(scene, tmp_path, monkeypatch):
    from sklearn.ensemble import RandomForestClassifier

    fits = []
    fit = RandomForestClassifier.fit
    monkeypatch.setattr(
        RandomForestClassifier, "fit", lambda *a, **k: fits.append(1) or fit(*a, **k)
    )
    settings = {**scene, "networks": FOREST, "methods": ["lac"], "export_plots": False}
    first = run_pipeline(PipelineConfig(**settings)).metrics
    again = run_pipeline(PipelineConfig(**settings)).metrics
    assert len(fits) == 1
    skip = ["seconds"]
    pd.testing.assert_frame_equal(first.drop(columns=skip), again.drop(columns=skip))
    # Another alpha only runs the method again.
    other = run_pipeline(PipelineConfig(**settings, alpha=0.4)).metrics
    assert len(fits) == 1 and other.coverage[0] < first.coverage[0]
    # Another folder can start from the finished steps.
    more = {**settings, "output_dir": str(tmp_path / "more")}
    run_pipeline(PipelineConfig(**more, continue_from=[settings["output_dir"]]))
    assert len(fits) == 1
    # Other training settings, data or splits are an error.
    with pytest.raises(StepMismatch, match="scaling: 'minmax' there, 'none' now"):
        run_pipeline(PipelineConfig(**settings, scaling="none"))
    with pytest.raises(StepMismatch, match="params"):
        run_pipeline(
            PipelineConfig(
                **{
                    **settings,
                    "networks": {"Forest": FOREST["Forest"] | {"max_depth": 2}},
                }
            )
        )
    with pytest.raises(ValueError, match="another split"):
        run_pipeline(PipelineConfig(**settings, seed=1))
    with pytest.raises(StepMismatch, match="split"):
        run_pipeline(
            PipelineConfig(
                **{**settings, "output_dir": str(tmp_path / "seed")},
                seed=1,
                continue_from=[settings["output_dir"]],
            )
        )
    # A file that was changed later is noticed.
    with open(tmp_path / "out/steps/Forest/baseline/arrays.npz", "ab") as file:
        file.write(b"x")
    with pytest.raises(StepMismatch, match="was changed"):
        run_pipeline(PipelineConfig(**settings, alpha=0.3))


def test_parts_then_the_whole_run(scene, tmp_path):
    settings = {
        **scene,
        "networks": {**FOREST, "Naive": "GaussianNB"},
        "models": ["baseline", "ensemble"],
        "members": 2,
        "methods": ["lac", "ensemble"],
    }
    folders = []
    for part in ("Forest/ensemble_2", "Forest", "Naive"):
        folders.append(str(tmp_path / part.replace("/", "_")))
        config = PipelineConfig(**{**settings, "output_dir": folders[-1]}, parts=[part])
        assert run_pipeline(config) is None
        assert not (tmp_path / folders[-1] / "metrics.csv").exists()
    trained = sorted(p.parent.name for p in (tmp_path / "Forest").rglob("done.json"))
    assert trained == ["baseline", "ensemble_1", "ensemble_2"]
    result = run_pipeline(PipelineConfig(**settings, continue_from=folders))
    assert (result.metrics.status == "ok").all() and len(result.metrics) == 4
    made = {p.parent.parent.name for p in (tmp_path / "out").rglob("done.json")}
    assert made == {"baseline_methods", "ensemble_methods"}


def test_failures_are_shown_and_the_rest_finishes(scene):
    result = run_pipeline(
        PipelineConfig(
            **scene,
            networks={"Bad": {"model": "RandomForestClassifier", "n_estimators": -1}}
            | FOREST,
            methods={
                "SplitCP": "lac",
                "Too many": {"method": "clustered", "clusters": 9},
            },
        )
    )
    status = result.metrics.set_index(["network", "method"]).status
    assert status["Forest", "SplitCP"] == "ok"
    assert "clusters must be" in status["Forest", "Too many"]
    assert status["Bad", "SplitCP"].startswith("error: RuntimeError: Bad/baseline")
    assert list(result.accuracy.network) == ["Forest"]


def test_broken_network_is_not_saved_as_finished(scene, tmp_path, monkeypatch):
    from clauq.pipeline.training import Trainer

    def broken(self, name, step, folder):
        return {"probabilities": np.full((720, 3), np.nan)}

    config = PipelineConfig(**scene, networks=FOREST, methods=["lac"])
    with monkeypatch.context() as patch:
        patch.setattr(Trainer, "_sklearn", broken)
        assert "that are not finite" in run_pipeline(config).metrics.status[0]
    assert not list((tmp_path / "out").rglob("done.json"))
    assert run_pipeline(config).metrics.status[0] == "ok"


def test_saved_probabilities_of_another_network(scene, tmp_path):
    rng = np.random.default_rng(3)
    p = rng.dirichlet(np.ones(3), (30, 24)).astype("float32")
    heads = rng.dirichlet(np.ones(3), (2, 30, 24))
    np.savez(tmp_path / "p.npz", scene=p, note=np.array(1))
    result = run_pipeline(
        PipelineConfig(
            **scene,
            probabilities={
                "Mine": {
                    "baseline": f"{tmp_path / 'p.npz'}:scene",
                    "multihead": heads,
                    "ensemble": heads,
                }
            },
            methods=["lac", "sacp", "multi_cp", "ensemble"],
        )
    )
    assert (result.metrics.status == "ok").all()
    split = result.split
    sets = conformal_sets(*split.held_out(p)[:3], 0.1, "lac")
    report = set_report(split.y("test"), sets)
    assert result.metrics.coverage[0] == report["coverage"]
    wrong = PipelineConfig(**scene, probabilities={"Mine": p[:5]}, methods=["lac"])
    assert "expected (30, 24, 3)" in run_pipeline(wrong).metrics.status[0]


def test_table_with_a_label_column(tmp_path):
    from sklearn.datasets import load_iris

    x, y = load_iris(return_X_y=True)
    frame = pd.DataFrame(x, columns=["a", "b ", "c", "d"])
    frame["kind"] = np.array(["setosa", "versicolor", "virginica"])[y]
    frame.loc[:4, "kind"] = "unknown"
    frame.to_csv(tmp_path / "iris.csv", index=False)
    result = run_pipeline(
        PipelineConfig(
            data=tmp_path / "iris.csv",
            labels="kind",
            features=["a", "b", "c"],
            unlabelled="unknown",
            scaling="standard",
            networks=["LogisticRegression"],
            methods=["lac", "class_conditional"],
            output_dir=tmp_path / "out",
        )
    )
    assert sum(result.split.sizes.values()) == 145
    assert "scene_one" not in result.metrics and result.accuracy.accuracy[0] > 0.7
    assert list(result.class_coverage)[3:] == ["setosa", "versicolor", "virginica"]
    assert not (tmp_path / "out/maps").exists()


def test_forms_of_the_data(tmp_path):
    image = np.arange(24.0).reshape(3, 4, 2)
    labels = np.array([[0, 5, 5, 7], [7, 7, 5, 5], [0, 7, 7, 5]])
    frame = pd.DataFrame(image.reshape(-1, 2), columns=["b1", "b2"])
    frame.to_csv(tmp_path / "x.csv", index=False)
    pd.DataFrame({"y": labels.ravel()}).to_csv(tmp_path / "y.csv", index=False)
    common = {"networks": ["GaussianNB"], "methods": ["lac"]}
    data = load_data(
        PipelineConfig(tmp_path / "x.csv", tmp_path / "y.csv", shape=(3, 4), **common)
    )
    np.testing.assert_array_equal(data.values, image)
    np.testing.assert_array_equal(data.labels, labels)
    assert data.unlabelled == 0 and data.class_names == ["5", "7"]
    one = load_data(PipelineConfig(image, labels, features=[1], **common))
    np.testing.assert_array_equal(one.values, image[..., 1:])
    band = load_data(PipelineConfig(image[..., 0], labels, **common))
    assert band.values.shape == (3, 4, 1)
    for x, y, message in [
        (image[:2], labels, "Expected an image"),
        (np.where(image > 20, np.nan, image), labels, "missing"),
        (image, labels + 0.5, "whole number"),
        (image, np.full((3, 4), 2), "two classes"),
        (image, "column", "column name"),
    ]:
        with pytest.raises(ValueError, match=message):
            load_data(PipelineConfig(x, y, **common))


def test_scaling_uses_training_samples_only():
    values = np.random.default_rng(1).normal(size=(200, 3)).astype("float32")
    values[:, 2] = 4  # a constant feature
    training = values[:50]
    scaled, low, span = scale(values, training)
    np.testing.assert_allclose(scaled[:50, :2].min(0), 0, atol=1e-6)
    np.testing.assert_allclose(scaled[:50, :2].max(0), 1, atol=1e-6)
    assert scaled[:, :2].max() > 1 and (scaled[:, 2] == 0).all()
    np.testing.assert_allclose((values - low) / span, scaled, atol=1e-6)
    clipped = scale(values, training, "percentile", (10, 90))[0]
    assert clipped.min() == 0 and clipped.max() == 1
    assert scale(values, training, "none")[0] is values


@pytest.mark.parametrize(
    "settings,message",
    [
        ({"networks": ()}, "Give networks"),
        ({"networks": ["ResNet"]}, "Unknown network 'ResNet'"),
        ({"networks": {"A": {"model": "GaussianNB", "size": 1}}}, "no parameters"),
        ({"networks": {"A": {"model": "ViT", "size": 1}}}, "no settings of its own"),
        ({"networks": {"A": {"size": 1}}}, "give its model"),
        ({"networks": {"a b": "GaussianNB", "a_b": "GaussianNB"}}, "share a folder"),
        ({"models": ["dapm"]}, "need one of"),
        ({"models": ["magic"]}, "Unknown models"),
        ({"methods": ["magic"]}, "Unknown method"),
        ({"methods": ["multi_cp"]}, "Add one of .'multihead'. to models"),
        (
            {"methods": {"A": {"method": "lac", "size": 1}}},
            "no arguments|unexpected keyword",
        ),
        ({"methods": {"A": {"size": 1}}}, "give its method"),
        ({"methods": []}, "at least one method"),
        ({"alpha": 1}, "alpha"),
        ({"epochs": 0}, "epochs"),
        ({"patch_size": 4}, "odd"),
        ({"scaling": "log"}, "scaling"),
        ({"credit_bounds": "log"}, "credit_bounds"),
        ({"percentiles": [98, 2]}, "percentiles"),
        ({"parts": ["ViT"]}, "No training step 'ViT'"),
        ({"probabilities": {"A": {"credit": "a.npz"}}}, "unknown"),
        (
            {
                "networks": ["ViT"],
                "models": ["dapm"],
                "probabilities": {"ViT": "p.npy"},
                "methods": ["lac"],
            },
            "Add ensemble to models",
        ),
    ],
)
def test_wrong_settings_are_found_before_reading_data(settings, message):
    with pytest.raises(ValueError, match=message):
        PipelineConfig("x.npy", "y.npy", **{"networks": ["GaussianNB"], **settings})


def test_settings_file_errors(tmp_path, capsys):
    path = tmp_path / "run.yaml"
    for text, message in [
        ("data: x.npy\nlabels: y.npy\nnetwork: ViT", "network"),
        ("networks: [ViT]", "Missing settings"),
        ("- a", "map names to values"),
        ("a: [", "not valid YAML"),
    ]:
        path.write_text(text)
        with pytest.raises(SystemExit):
            main([str(path)])
        assert message in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main([str(path), "--alpha", "0.2"])
    assert "only --part" in capsys.readouterr().err


@pytest.mark.parametrize("module", ["pandas", "openpyxl", "matplotlib", "tensorflow"])
def test_missing_packages_are_named_before_training(scene, monkeypatch, module):
    monkeypatch.setitem(sys.modules, module, None)
    network = "AlexNet" if module == "tensorflow" else "GaussianNB"
    config = PipelineConfig(**scene, networks=[network], methods=["lac"])
    message = rf'needs {module}.*pip install "clauq\[all\]"'
    with pytest.raises(ImportError, match=message):
        run_pipeline(config)


def test_study_networks_from_data_to_excel(tmp_path):
    pytest.importorskip("tensorflow")
    rng = np.random.default_rng(0)
    labels = np.repeat([1, 2], 12)[:, None] * np.ones((24, 24), int)
    image = rng.normal(0, 0.3, (24, 24, 3)) + labels[..., None]
    labels[:, ::3] = 0
    settings = {
        "data": image,
        "labels": labels,
        "networks": ["GFNet"],
        "models": ["baseline", "ensemble", "credit", "multihead", "dapm"],
        "members": 2,
        "epochs": 1,
        "dapm_epochs": 1,
        "dapm_draws": 3,
        "batch_size": 32,
        "methods": {
            "SplitCP": "lac",
            "SACP": "sacp",
            "Multi-CP": {"method": "multi_cp", "score": "raps", "random_state": 1},
            "Multi-CP smoothed": {"method": "multi_cp", "smooth": 3},
            "CreDE": {"method": "ensemble", "models": "ensemble"},
            "Flip rate": "flip_rate",
            "CREDIT": "credit",
        },
        "output_dir": tmp_path / "out",
    }
    result = run_pipeline(PipelineConfig(**settings))
    assert (result.metrics.status == "ok").all(), list(result.metrics.status)
    rows = set(zip(result.metrics.model, result.metrics.method, strict=True))
    assert rows == {
        ("baseline", "SplitCP"),
        ("baseline", "SACP"),
        ("ensemble", "CreDE"),
        ("ensemble", "Flip rate"),
        ("credit", "CREDIT"),
        ("multihead", "Multi-CP"),
        ("multihead", "Multi-CP smoothed"),
        ("dapm", "SplitCP"),
        ("dapm", "SACP"),
        ("dapm", "Flip rate"),
    }
    steps = tmp_path / "out/steps/GFNet"
    assert {p.name for p in steps.glob("*/model.keras")} == {"model.keras"}
    assert (steps / "dapm/history_stage1.csv").exists()
    for name in ("baseline", "ensemble", "credit", "multihead", "dapm"):
        assert (tmp_path / f"out/maps/GFNet_{name}.png").exists()

    # Members differ, and the second run trains nothing.
    draws = [
        np.load(steps / f"ensemble_{i}/arrays.npz")["probabilities"] for i in (1, 2)
    ]
    assert not np.array_equal(*draws)
    before = {p: p.stat().st_mtime_ns for p in steps.rglob("done.json")}
    run_pipeline(PipelineConfig(**settings))
    assert before == {p: p.stat().st_mtime_ns for p in steps.rglob("done.json")}

    # Bounds as in the study have the same settings as steps from before the choice.
    path = steps / "credit/done.json"
    assert json.loads(path.read_text())["made_from"]["bounds"] == "around_mean"
    more = {**settings, "credit_bounds": "separate", "output_dir": tmp_path / "study"}
    more |= {"models": ["ensemble", "credit"], "methods": ["credit"]}
    result = run_pipeline(PipelineConfig(**more))
    assert (result.metrics.status == "ok").all()
    done = json.loads((tmp_path / "study/steps/GFNet/credit/done.json").read_text())
    assert "bounds" not in done["made_from"]

    # With a given baseline, DAPM is trained on the first ensemble member.
    given = np.load(steps / "baseline/arrays.npz")["probabilities"]
    more = {**settings, "output_dir": tmp_path / "given"}
    more |= {"models": ["ensemble", "dapm"], "probabilities": {"GFNet": given}}
    more["methods"] = ["lac", "flip_rate"]
    result = run_pipeline(PipelineConfig(**more))
    assert (result.metrics.status == "ok").all()
    done = json.loads((tmp_path / "given/steps/GFNet/dapm/done.json").read_text())
    assert done["made_from"]["backbone"] == "ensemble_1"
    assert not (tmp_path / "given/steps/GFNet/baseline").exists()

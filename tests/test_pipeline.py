"""Run settings, the pipeline and the clauq-run command."""

import json
import sys

import numpy as np
import pytest

from clauq.conformal import conformal_sets
from clauq.metrics import classification_report, set_report
from clauq.pipeline import RunConfig, compare, main, run_pipeline


@pytest.fixture
def saved(tmp_path):
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(4), 300)
    y = (p.cumsum(1) > rng.random((300, 1))).argmax(1)
    path = tmp_path / "data.npz"
    np.savez(path, cal=p[:200], y_cal=y[:200], test=p[200:], y_test=y[200:])
    return path, p[:200], y[:200], p[200:], y[200:]


def test_cli(tmp_path, monkeypatch, capsys):
    p = np.tile([[0.9, 0.1], [0.2, 0.8]], (30, 1))
    path = tmp_path / "data.npz"
    np.savez(path, cal=p, y_cal=p.argmax(1), test=p, y_test=p.argmax(1))
    monkeypatch.setattr(sys, "argv", ["clauq-run", str(path), "--method", "all"])
    main()
    assert len(json.loads(capsys.readouterr().out)["methods"]) == 6


def test_run_matches_the_functions(saved):
    path, cal, y_cal, test, y_test = saved
    assert RunConfig(path) == RunConfig(path, method="lac", alpha=0.1, bins=15)
    report = run_pipeline(RunConfig(path, "raps", 0.2, {"penalty": 0.05}, bins=5))
    sets = conformal_sets(cal, y_cal, test, 0.2, "raps", penalty=0.05)
    assert report == {
        **classification_report(y_test, test, 5),
        **set_report(y_test, sets, alpha=0.2),
    }
    everything = run_pipeline(RunConfig(path, "all", 0.2))
    assert everything == compare(cal, y_cal, test, y_test, 0.2)


def test_several_heads_can_be_run(tmp_path):
    rng = np.random.default_rng(1)
    p = rng.dirichlet(np.ones(3), (2, 90))
    y = np.arange(90) % 3
    path = tmp_path / "heads.npz"
    np.savez(path, cal=p[:, :60], y_cal=y[:60], test=p[:, 60:], y_test=y[60:])
    report = run_pipeline(RunConfig(path, "multi_cp"))
    assert len(report["class_coverage"]) == 3


@pytest.mark.parametrize(
    "settings,message",
    [
        ({"file": ""}, "file"),
        ({"method": "magic"}, "Unknown method"),
        ({"method": "ensemble"}, "Unknown method"),
        ({"alpha": 0}, "alpha"),
        ({"alpha": 1.5}, "alpha"),
        ({"alpha": "0.1"}, "alpha"),
        ({"bins": 0}, "bins"),
        ({"bins": 2.5}, "bins"),
        ({"params": {"penalty": 1}}, "no parameters"),
        ({"params": [1]}, "params"),
        ({"method": "all", "params": {"penalty": 1}}, "single method"),
        ({"output": 3}, "output"),
    ],
)
def test_settings_are_checked_before_reading_data(settings, message):
    with pytest.raises(ValueError, match=message):
        RunConfig(**{"file": "missing.npz", **settings})


def test_command_options_and_settings_file(saved, tmp_path, capsys):
    path, cal, y_cal, test, y_test = saved
    config = tmp_path / "run.json"
    config.write_text(
        json.dumps({"file": str(path), "method": "aps", "params": {"random_state": 2}})
    )
    out = tmp_path / "report.json"
    main(["--config", str(config), "--alpha", "0.3", "--output", str(out)])
    printed = json.loads(capsys.readouterr().out)
    sets = conformal_sets(cal, y_cal, test, 0.3, "aps", random_state=2)
    assert printed["mean_size"] == set_report(y_test, sets)["mean_size"]
    assert json.loads(out.read_text()) == printed

    main([str(path), "--method", "saps", "--param", "weight=0.3", "--bins", "4"])
    printed = json.loads(capsys.readouterr().out)
    sets = conformal_sets(cal, y_cal, test, 0.1, "saps", weight=0.3)
    assert printed["mean_size"] == set_report(y_test, sets)["mean_size"]


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["data.npz", "--alpha", "2"],
        ["data.npz", "--method", "magic"],
        ["data.npz", "--param", "weight"],
        ["data.npz", "--param", "weight=1"],
        ["--config", "missing.json"],
    ],
)
def test_command_reports_wrong_settings(argv, capsys):
    with pytest.raises(SystemExit) as error:
        main(argv)
    assert error.value.code == 2
    assert "usage:" in capsys.readouterr().err


def test_settings_file_rejects_unknown_names(tmp_path):
    path = tmp_path / "run.json"
    path.write_text('{"file": "a.npz", "aplha": 0.1}')
    with pytest.raises(ValueError, match="aplha"):
        RunConfig.from_file(path)
    path.write_text("[]")
    with pytest.raises(ValueError, match="JSON object"):
        RunConfig.from_file(path)

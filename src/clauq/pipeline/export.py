"""Write the tables, the maps and the Excel file of a run."""

from __future__ import annotations

import json

import numpy as np

from .._optional import require

TABLES = ("metrics", "accuracy", "class_coverage", "confusion", "uncertainty")


def export(result, config, data, store) -> None:
    """Write one CSV per table, and the workbook and maps if they are wanted."""
    folder = result.output_dir
    split = _split_table(result.split, data.class_names)
    split.to_csv(folder / "split.csv", index=False)
    for name in TABLES:
        getattr(result, name).to_csv(folder / f"{name}.csv", index=False)
    if config.export_excel:
        from ..reporting import write_excel

        text = (folder / "config.json").read_text(encoding="utf-8")
        tables = {name: getattr(result, name) for name in TABLES}
        write_excel(
            folder / "results.xlsx",
            {"settings": _settings_table(json.loads(text)), "split": split, **tables},
        )
    if config.export_plots and data.is_image:
        from ..reporting import save_maps

        save_maps(result, data.class_names, store)


def _split_table(split, names):
    sets = ("train", "validation", "calibration", "test")
    counts = {s: np.bincount(split.y(s), minlength=len(names)) for s in sets}
    frame = require("pandas").DataFrame({"class": names, **counts})
    frame["all"] = frame[list(sets)].sum(axis=1)
    total = frame.drop(columns="class").sum()
    frame.loc[len(frame)] = ["all classes", *total]
    return frame


def _settings_table(content):
    rows = [
        {"part": part, "name": name, "value": _text(value)}
        for part in ("split", "versions", "settings")
        for name, value in content[part].items()
    ]
    return require("pandas").DataFrame(rows)


def _text(value):
    return value if isinstance(value, str | int | float) else json.dumps(value)

"""Excel export."""

from __future__ import annotations

from pathlib import Path

from .._optional import require

NOTES = {
    "accuracy": "Share of test samples whose most probable class is right.",
    "kappa, macro_f1": "Cohen's kappa, and the F1 score averaged over the classes.",
    "nll, brier, ece": "Log loss, Brier score and calibration error; lower is better.",
    "coverage": "Share of test samples whose set of classes holds the true class.",
    "lowest_class_coverage": "Coverage of the class with the lowest coverage.",
    "lowest_class": "That class, by its label in the data (and its name, if given).",
    "mean_set_size": "Average number of classes in a set. Empty sets count as 0.",
    "one, several, none": "Test samples whose set has one class, more, or none.",
    "scene_...": "The same counts for every pixel of the image, labelled or not.",
    "status": "ok, or the error that stopped this method.",
    "confusion": "Test samples: one row per true class, one column per predicted class.",
    "uncertainty": "Mean of each measure on all, right and wrong test samples, and on "
    "every sample of the data.",
}


def write_excel(path, tables) -> Path:
    """Write one sheet per table (name to data frame) and a sheet that explains them."""
    pandas = require("pandas")
    require("openpyxl")
    path = Path(path)
    notes = pandas.DataFrame(NOTES.items(), columns=["column", "meaning"])
    with pandas.ExcelWriter(path, engine="openpyxl") as writer:
        for name, table in {**tables, "notes": notes}.items():
            table = table.drop(columns="traceback", errors="ignore")
            table.to_excel(writer, sheet_name=name, index=False)
            _format(writer.sheets[name])
    return path


def _format(sheet):
    from openpyxl.utils import get_column_letter

    sheet.freeze_panes = "A2"
    if sheet.max_row > 1:
        sheet.auto_filter.ref = sheet.dimensions
    for i, column in enumerate(sheet.iter_cols(), 1):
        for cell in column:
            if isinstance(cell.value, float):
                cell.number_format = "0.0000"
        longest = max(
            6 if isinstance(c.value, float) else len(str(c.value or "")) for c in column
        )
        sheet.column_dimensions[get_column_letter(i)].width = min(longest, 60) + 4

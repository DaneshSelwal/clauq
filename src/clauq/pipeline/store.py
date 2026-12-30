"""Finished steps on disk, so that a run can continue without mixing settings."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .._version import __version__

logger = logging.getLogger("clauq.pipeline")


class StepMismatch(ValueError):
    """A saved step was made with other settings, data or split."""


@dataclass
class Step:
    """One finished step: its folder and the checksum of its arrays."""

    folder: Path
    sha256: str

    def load(self) -> dict[str, np.ndarray]:
        """Return the saved arrays, or raise if the file was changed."""
        path = self.folder / "arrays.npz"
        if _sha256(path) != self.sha256:
            raise StepMismatch(f"{path} was changed after it was saved")
        with np.load(path, allow_pickle=False) as data:
            return {name: data[name] for name in data.files}


class Store:
    """Run each step once and keep its result under ``steps/``.

    ``made_from`` holds all that decides the result of a step, including the checksums
    of the steps it builds on. A saved step is used only if this is the same.
    """

    def __init__(self, folder, continue_from=()):
        self.folder = Path(folder)
        self.others = [Path(p) for p in continue_from]
        self.finished: dict[str, Step] = {}
        for path in self.others:
            if not path.is_dir():
                raise ValueError(f"continue_from: {path} is not a folder")

    def find(self, name, made_from, *, replace=False) -> Step | None:
        """Return the saved step, or None if it still has to be made.

        A step made from something else raises :class:`StepMismatch`; with ``replace``
        it counts as not made.
        """
        made_from = json.loads(json.dumps(made_from))
        for root in (self.folder, *self.others):
            folder = root / "steps" / name
            if not (folder / "done.json").is_file():
                continue
            saved = json.loads((folder / "done.json").read_text(encoding="utf-8"))
            old = saved["made_from"]
            if old == made_from:
                return Step(folder, saved["sha256"])
            if not replace:
                changed = [
                    f"{k}: {old.get(k)!r} there, {made_from.get(k)!r} now"
                    for k in sorted({*old, *made_from})
                    if old.get(k) != made_from.get(k)
                ]
                raise StepMismatch(
                    f"{folder} was made with other settings ({'; '.join(changed)}). "
                    "Use another output_dir, or delete that folder to make it again"
                )
        return None

    def step(self, name, made_from, make, *, replace=False) -> Step:
        """Return the saved step, or call ``make(folder)`` and save its arrays."""
        found = self.find(name, made_from, replace=replace)
        if found is not None:
            if name not in self.finished:
                logger.info("%s: already done, using %s", name, found.folder)
            self.finished[name] = found
            return found
        logger.info("%s: started", name)
        start = time.time()
        folder = self.folder / "steps" / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "done.json").unlink(missing_ok=True)
        arrays = make(folder)
        np.savez_compressed(folder / "arrays.npz", **arrays)
        done = {
            "made_from": made_from,
            "sha256": _sha256(folder / "arrays.npz"),
            "seconds": round(time.time() - start, 1),
            "clauq": __version__,
        }
        # Written last: a step that was cut off has no done.json and is made again.
        text = json.dumps(done, indent=2)
        (folder / "done.json").write_text(text + "\n", encoding="utf-8")
        logger.info("%s: done in %.0f s", name, done["seconds"])
        self.finished[name] = Step(folder, done["sha256"])
        return self.finished[name]


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as file:
        while block := file.read(1 << 20):
            h.update(block)
    return h.hexdigest()

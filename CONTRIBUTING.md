# Contributing to clauq

Use Python 3.10 or newer in a fresh virtual environment. Run these checks from the repository root.

```sh
python -m pip install -e ".[dev]"
ruff check src examples tests tools
ruff format --check src examples tests tools
pytest -q
mkdocs build --strict
```

Include a small regression test with each fix. A new method is one class; see [Adding a method](docs/guide/new-method.md). For new uncertainty methods, document the score, assumptions, calibration split and handling of ties. Give a primary reference and identify any adaptations. If the method claims a guarantee, add a Monte-Carlo test to `tests/test_statistical.py` and check that it fails on a deliberately broken version. Keep evaluation labels out of fitting and tuning. Use small public or synthetic fixtures and keep model weights and private data out of Git.

## Tests

`tests/` has one file per area. `test_contract.py` checks that every registered method follows the common rule. The
"Same numbers as 0.2.0" workflow (`tools/parity/`) runs the same seeded problems with clauq 0.2.0 from PyPI and with
your code and requires identical results. Training is compared on one thread, because on several threads even 0.2.0
does not repeat itself exactly; `tools/parity/repeat.py` measures that.

## Releasing

Update `src/clauq/_version.py` and `CHANGELOG.md`, then push a tag `vX.Y.Z`. The release workflow builds the
sdist and wheel, tests them and attaches them to a GitHub release. It does not publish to PyPI. To do that, run the
workflow by hand on the tag with `publish_to_pypi` ticked.

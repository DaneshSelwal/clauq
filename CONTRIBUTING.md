# Contributing to clauq

Use Python 3.10 or newer in a fresh virtual environment. Run these checks from the repository root.

```sh
python -m pip install -e ".[dev]"
ruff check src examples tests tools
ruff format --check src examples tests tools
pytest -q
mkdocs build --strict
```

Include a small regression test with each fix. For new uncertainty methods, document the score, assumptions, calibration split and handling of ties. Give a primary reference and identify any adaptations. If the method claims a guarantee, add a Monte-Carlo test to `tests/test_statistical.py` and check that it fails on a deliberately broken version. Keep evaluation labels out of fitting and tuning. Use small public or synthetic fixtures and keep model weights and private data out of Git.

## Releasing

Update `src/clauq/_version.py` and `CHANGELOG.md`, then push a tag `vX.Y.Z`. The release workflow builds the
sdist and wheel, tests them, attaches them to a GitHub release and publishes to PyPI by trusted publishing.

# Contributing to clauq

Use Python 3.10 or newer in a fresh virtual environment. Run these checks from the repository root.

```sh
python -m pip install -e ".[dev]"
ruff check src examples tests tools
ruff format --check src examples tests tools
pytest -q
mkdocs build --strict
```

Include a small regression test with each fix. For new uncertainty methods, document the score, assumptions, calibration split and handling of ties. Give a primary reference and identify any adaptations. Keep evaluation labels out of fitting and tuning. Use small public or synthetic fixtures and keep model weights and private data out of Git.

# Installation

clauq needs Python 3.10 or newer. The core depends only on NumPy, SciPy and scikit-learn.

```sh
python -m pip install "clauq @ git+https://github.com/DaneshSelwal/clauq@v0.4.0"
```

Version 0.4.0 is on [GitHub releases](https://github.com/DaneshSelwal/clauq/releases) only.
`pip install clauq` gives 0.3.0 from [PyPI](https://pypi.org/project/clauq/), without the `report` and `all` extras
and the full run from data to Excel. For the latest unreleased code:

```sh
python -m pip install "clauq @ git+https://github.com/DaneshSelwal/clauq"
```

## Optional extras

| Extra | Installs | Needed for |
|---|---|---|
| `all` | `models` and `report` | [from data to Excel](end-to-end.md) with everything |
| `report` | pandas, openpyxl, matplotlib, PyYAML | settings files, tables, the Excel file and maps; enough for scikit-learn classifiers and saved probabilities |
| `models` | TensorFlow 2.16 to 2.22 | `clauq.models`: the study's AlexNet, GFNet and ViT-UNet, their training, multi-head models and DAPM |
| `dev` | pytest, ruff, MkDocs, build, twine | tests, lint and this website |

```sh
python -m pip install "clauq[all] @ git+https://github.com/DaneshSelwal/clauq@v0.4.0"
```

Each dependency also has an upper version limit: the newest release series that passed the tests. pip therefore does
not install a newer, untested version. The limits are raised after the tests pass with it.

`clauq.models` is the only part that imports TensorFlow, and only when you import it.

## From a clone

```sh
git clone https://github.com/DaneshSelwal/clauq.git
cd clauq
python -m pip install -e ".[dev]"
pytest -q
python examples/quickstart.py
python examples/scene.py
```

## Check the installation

```sh
python -c "import clauq; print(clauq.__version__)"
clauq-run --version
clauq-scene --version
```

The [Colab CPU notebook](https://colab.research.google.com/github/DaneshSelwal/clauq/blob/main/examples/colab_cpu.ipynb)
installs clauq in a fresh runtime and runs the same checks.

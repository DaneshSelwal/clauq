# clauq

[![Tests](https://github.com/DaneshSelwal/clauq/actions/workflows/tests.yml/badge.svg)](https://github.com/DaneshSelwal/clauq/actions/workflows/tests.yml)
[![Docs](https://github.com/DaneshSelwal/clauq/actions/workflows/docs.yml/badge.svg)](https://daneshselwal.github.io/clauq/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

[Documentation](https://daneshselwal.github.io/clauq/) · [API reference](https://daneshselwal.github.io/clauq/api/) · [Benchmarks](docs/benchmark.md) · [Contributing](CONTRIBUTING.md)

Estimate uncertainty for classification from a fitted model's probability arrays or train a scikit-learn classifier with a reserved calibration split. The library supports tabular data and spatial scenes. It is an independent package inspired by the [classification study](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DaneshSelwal/clauq/blob/main/examples/colab_cpu.ipynb)

Run the CPU notebook on Iris, Wine, Digits and a simulated scene. It installs the pinned test revision in a temporary directory and checks both command-line tools and the regression suite.

## Remote sensing study

[DIAS and 6-Band results](docs/study.md) cover AlexNet, GFNet and ViT-UNet. The replay matched 42 published overall and 315 per-class coverage values. Use `clauq-scene --method sacp` for the stage 02 scoring rule and `clauq-run --method rc3p` for stage 01 rank calibration. Install `.[models]` to build the study models. Custom classifiers can supply patch probabilities directly.

## Install locally

Use Python 3.10 or newer in a virtual environment.

```sh
git clone https://github.com/DaneshSelwal/clauq.git
cd clauq
python -m pip install -e ".[dev]"
python examples/quickstart.py
python examples/scene.py
pytest -q
```

## Predict a set of labels

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from clauq.conformal import SplitConformalClassifier
from clauq.metrics import set_report

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=7)
model = SplitConformalClassifier(LogisticRegression(max_iter=500), random_state=42)
model.fit(X_train, y_train)
mask = model.predict_set(X_test, alpha=0.05)
print(model.classes_[mask[0]])
print(set_report(y_test, mask, classes=model.classes_, alpha=0.05))
```

Each row contains one boolean per class. An empty row means no candidate passed the threshold. Pass `calibration=(X_cal, y_cal)` to fit when you already have a disjoint calibration split.

## Evaluate saved probabilities

Save an NPZ with `cal` and `test` probability matrices and corresponding integer vectors `y_cal` and `y_test`. Column indices start at zero. Use the same column order throughout.

```sh
clauq-run predictions.npz --method all --alpha 0.05
```

The command compares LAC, APS, RAPS, SAPS, class-conditional LAC and clustered LAC. It reports coverage, set size, empty and singleton rates, per-class coverage, accuracy, Brier score, log loss and calibration error. See the [method guide](docs/methods.md) for assumptions and limitations.

## Produce pixel-level uncertainty maps

Run `python examples/scene.py` for a self-contained simulated scene. For a trained classifier, save the full scene probabilities and the original held-out masks.

```python
import numpy as np

np.savez("scene.npz", probabilities=p, labels=labels,
         calibration=masks["calibration"], evaluation=masks["evaluation"])
```

Use a probability cube of shape (height, width, classes). The label map uses 1 through C in column order and 0 for unlabelled pixels. Each mask is a boolean grid of the same height and width. Keep training pixels out of both masks.

```sh
clauq-scene scene.npz results --window 5 --alpha 0.05
```

Open `results/report.json` for held-out metrics and `results/maps.npz` for the full-scene maps. Choose a new directory for each run.

## Project status

Development version 0.1.0. See the [changelog](CHANGELOG.md), [citation](CITATION.cff) and [security policy](SECURITY.md). The remote sensing replay covers selected methods on two scenes. Full twelve-stage reproduction remains in development.

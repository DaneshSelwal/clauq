<p align="center"><img src="https://raw.githubusercontent.com/DaneshSelwal/clauq/main/docs/assets/clauq.png" width="420" alt="clauq"></p>

# clauq: classification uncertainty quantification

[![Website](https://img.shields.io/badge/website-documentation-3f51b5)](https://daneshselwal.github.io/clauq/)
[![Tests](https://github.com/DaneshSelwal/clauq/actions/workflows/tests.yml/badge.svg)](https://github.com/DaneshSelwal/clauq/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/clauq)](https://pypi.org/project/clauq/)
[![Release](https://img.shields.io/github/v/release/DaneshSelwal/clauq?sort=semver)](https://github.com/DaneshSelwal/clauq/releases)
[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DaneshSelwal/clauq/blob/main/examples/colab_cpu.ipynb)

`clauq` is a Python library that turns the class probabilities of any fitted classifier into **prediction
sets** with a stated coverage guarantee, and maps uncertainty over whole **remote sensing scenes**. Each
guarantee is checked by Monte-Carlo tests.

| Family | Methods | Guarantee |
|---|---|---|
| Split conformal | LAC, APS, RAPS, SAPS (deterministic or randomized) | marginal coverage ≥ 1−α |
| Class-wise | class-conditional, clustered | ≥ 1−α per class, per cluster |
| Rank-calibrated | RC3P (study notebook version) | empirical |
| Spatial | smoothed scores, SACP | empirical under spatial block splits |
| Multi-head | Bonferroni intersection (Multi-CP) | ≥ 1−α if every head is valid |
| Ensembles | entropy decomposition, credal sets, flip rate | none (descriptive) |

**→ Theory, guarantees, API reference and the DIAS / 6-Band replay: [documentation website](https://daneshselwal.github.io/clauq/)**

## Install

```bash
pip install clauq            # core
pip install "clauq[models]"  # + TensorFlow study models
```

The core needs only NumPy, SciPy and scikit-learn ([installation](https://daneshselwal.github.io/clauq/guide/installation/)).

## Quick start

```python
from sklearn.linear_model import LogisticRegression
from clauq.conformal import SplitConformalClassifier
from clauq.metrics import set_report

model = SplitConformalClassifier(LogisticRegression(max_iter=500), random_state=0)
sets = model.fit(X_train, y_train).predict_set(X_test, alpha=0.1)   # boolean (n, classes)
print(set_report(y_test, sets, classes=model.classes_, alpha=0.1))  # coverage, size, per class
```

From saved probabilities: `clauq-run predictions.npz --method all`. For a classified scene:
`clauq-scene scene.npz results --method sacp`. See the
[quick start](https://daneshselwal.github.io/clauq/guide/quickstart/) and
[choosing a method](https://daneshselwal.github.io/clauq/guide/choosing/).

## Remote sensing study

clauq restores the AlexNet, GFNet and ViT-UNet checkpoints of the
[Classification Uncertainty Quantification study](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis)
and reproduces its split, class-conditional, RC3P and SACP results on DIAS and 6-Band: 42 overall and 315
per-class coverage values matched ([results](https://daneshselwal.github.io/clauq/study/)). Version 0.2.0 adds
the remaining stages (CREDIT, CreDE, multi-head, Multi-CP, DAPM) and replays them from the study's
checkpoints on nine scenes; Pavia Centre has no checkpoints and was not checked.
`tools/run_end_to_end.py` retrains everything on one scene
([pipeline](https://daneshselwal.github.io/clauq/pipeline/)).

## Repository layout

```text
src/clauq/     conformal, metrics, benchmark, ensemble, spatial, scene, models (optional TensorFlow)
tests/         unit tests, Monte-Carlo coverage tests (test_statistical.py), study replay checks
examples/      quick start, simulated scene, Colab CPU and GPU notebooks
docs/          website source (MkDocs)
tools/         study replay, benchmark and Kaggle check scripts
```

## Citation

See [`CITATION.cff`](CITATION.cff), and cite the papers of the methods you use
([bibliography](https://daneshselwal.github.io/clauq/bibliography/)).

## Authors

* **Danesh Selwal**: author and maintainer.
* **Claude (Anthropic)**, AI assistant (Claude Opus models in Claude Code): contributed under the author's direction.
  Details: [Authors](https://daneshselwal.github.io/clauq/authors/).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md), the [changelog](CHANGELOG.md) and the [security policy](SECURITY.md).

## License

[Apache-2.0](LICENSE). The study model builders are adapted from Apache-2.0 code
([credits](https://daneshselwal.github.io/clauq/credits/)).

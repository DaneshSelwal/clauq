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
pip install "clauq @ git+https://github.com/DaneshSelwal/clauq@v0.4.0"        # core
pip install "clauq[all] @ git+https://github.com/DaneshSelwal/clauq@v0.4.0"   # + TensorFlow study models, Excel and maps
```

Version 0.4.0 is on GitHub only. `pip install clauq` gives 0.3.0, without the full run from data to Excel.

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

Every method has the same calls, so they are easy to swap:

```python
from clauq import available_methods, get_method

result = get_method("raps", penalty=0.05).fit(p_cal, y_cal).predict_result(p_test, alpha=0.1)
result.prediction, result.sets, result.uncertainty   # labels, boolean sets, per-sample measures
print(list(available_methods()))
```

[Adding a method](https://daneshselwal.github.io/clauq/guide/new-method/) takes one class.

From saved probabilities: `clauq-run predictions.npz --method all`. For a classified scene:
`clauq-scene scene.npz results --method sacp`. See the
[quick start](https://daneshselwal.github.io/clauq/guide/quickstart/) and
[choosing a method](https://daneshselwal.github.io/clauq/guide/choosing/).

## From data to Excel

One settings file and one command: load, split once, scale, train, run every method, write tables, maps and Excel.

```yaml
# settings.yaml
data: scene.mat
labels: labels.mat          # 0 = unlabelled
scaling: percentile         # limits from the training pixels only
networks: [AlexNet, GFNet, ViT]
methods: {SplitCP: lac, CCP: class_conditional, RC3P: rc3p}
alpha: 0.05
output_dir: results
```

```bash
clauq-run settings.yaml     # writes results/results.xlsx
```

It continues after a stop, trains in parts, and also takes tables with scikit-learn classifiers or the saved
probabilities of your own network ([guide](https://daneshselwal.github.io/clauq/guide/end-to-end/)).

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
src/clauq/
  _base.py     the rule every method follows, and the method registry
  conformal/   scores, thresholds, prediction sets, Multi-CP, RC3P, scikit-learn wrapper
  ensemble/    entropy decomposition, credal sets, flip rate, CREDIT
  spatial/     spatial split, smoothing, SACP, scene evaluation (clauq-scene)
  metrics/     set and probability metrics
  pipeline/    settings, full runs from data to Excel, method comparison (clauq-run)
  reporting/   Excel file and maps (optional report extra)
  models/      study models, training, multi-head and DAPM (optional TensorFlow)
tests/         one file per area, the method rule (test_contract.py), Monte-Carlo coverage (test_statistical.py)
examples/      quick start, simulated scene, Colab CPU and GPU notebooks
docs/          website source (MkDocs)
tools/         study replay, benchmark, Kaggle checks and the comparison with 0.2.0 (parity/)
```

## Citation

See [`CITATION.cff`](CITATION.cff), and cite the papers of the methods you use
([bibliography](https://daneshselwal.github.io/clauq/bibliography/)).

## Authors

* **Danesh Selwal**: principal author and maintainer.
* **Dr. Mahesh Pal**: co-author and supervisor.
* **Claude (Anthropic)**, AI assistant (Claude Opus models in Claude Code): contributed under the principal author's direction.
  Details: [Authors](https://daneshselwal.github.io/clauq/authors/).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md), the [changelog](CHANGELOG.md) and the [security policy](SECURITY.md).

## License

[Apache-2.0](LICENSE). The study model builders are adapted from Apache-2.0 code
([credits](https://daneshselwal.github.io/clauq/credits/)).

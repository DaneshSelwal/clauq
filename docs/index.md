---
description: clauq turns any probabilistic classifier into one that returns prediction sets with a stated coverage guarantee, and maps uncertainty over remote sensing scenes.
---

<img class="hero-logo" src="assets/clauq.svg" alt="clauq">

# clauq: classification uncertainty quantification

clauq takes the class probabilities of a fitted classifier (a scikit-learn estimator, a neural network
or saved arrays) and returns **prediction sets**: for every example, the labels that cannot be ruled out
at a chosen error level \(\alpha\). It also maps uncertainty over whole remote sensing scenes, summarises
ensemble disagreement and reports calibration. Each guarantee stated on this site is checked by a
Monte-Carlo test in [`tests/test_statistical.py`](https://github.com/DaneshSelwal/clauq/blob/main/tests/test_statistical.py).

| Family | Methods | Guarantee |
|---|---|---|
| Split conformal | LAC, APS, RAPS, SAPS (deterministic or randomized) | marginal coverage \(\ge 1-\alpha\); \(\le 1-\alpha+\frac{1}{n+1}\) without ties |
| Class-wise | class-conditional (Mondrian), clustered | per class \(\ge 1-\alpha\); per cluster \(\ge 1-\alpha\) |
| Rank-calibrated | RC3P, as in the study notebook | empirical (calibration data reused) |
| Spatial | neighbourhood-smoothed scores, SACP | as split conformal if pixels are exchangeable; empirical under spatial splits |
| Multi-head | Bonferroni intersection (Multi-CP) | \(\ge 1-\alpha\) if every head is valid |
| Ensembles | entropy decomposition, credal sets, flip rate | none (descriptive) |

<div class="grid cards" markdown>

- **Getting started**: [install](guide/installation.md), the [quick start](guide/quickstart.md) and
  [how to choose a method](guide/choosing.md).
- **Theory**: what each [score](methods/scores.md) measures, the [conformal
  guarantee](methods/foundations.md) and its limits.
- **Remote sensing**: [spatial scenes](guide/scenes.md), [SACP](methods/spatial.md) and the
  [DIAS and 6-Band replay](study.md) of the classification study.
- **Reference**: the [API](api/index.md), [command-line tools](guide/cli.md) and
  [bibliography](bibliography.md).

</div>

## In five lines

```python
from sklearn.linear_model import LogisticRegression
from clauq.conformal import SplitConformalClassifier

model = SplitConformalClassifier(LogisticRegression(max_iter=500), random_state=0)
sets = model.fit(X_train, y_train).predict_set(X_test, alpha=0.1)   # boolean (n, classes)
```

Each row of `sets` holds one boolean per class in `model.classes_`. On new exchangeable data the true
label is in the set at least 90 % of the time on average.

## Relation to the classification study

clauq is an independent library inspired by the
[Classification Uncertainty Quantification study](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis).
It restores the study's AlexNet, GFNet and ViT-UNet checkpoints and reproduces its split,
class-conditional, RC3P and SACP results on DIAS and 6-Band: 42 overall and 315 per-class coverage values
matched ([details](study.md)). CREDIT, CreDE, Multi-CP and DAPM are replayed from the study's checkpoints on
nine scenes. Pavia Centre has no checkpoints and was not checked.

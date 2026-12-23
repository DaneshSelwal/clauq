# Methods and assumptions

Every method in clauq turns class probabilities into a **set of labels**, or summarises how uncertain they
are. The pages below give the definitions, the guarantee each one has, and what it assumes.

| Page | Methods | Guarantee |
|---|---|---|
| [Conformal foundations](foundations.md) | split threshold, ties, randomization, sample size | \(1-\alpha\) marginal, exchangeable data |
| [Scores](scores.md) | LAC, APS, RAPS, SAPS | same guarantee; different set shapes |
| [Class-wise coverage](conditional.md) | class-conditional, clustered, RC3P | per class; per cluster; empirical |
| [Spatial scores](spatial.md) | smoothed scores, SACP | empirical under spatial block splits |
| [Multi-head sets](multi-head.md) | Multi-CP | \(1-\alpha\) by the union bound |
| [Ensembles](ensemble.md) | entropy decomposition, bounds, credal sets, flip rate | none |
| [Metrics](metrics.md) | coverage, set size, ECE, Brier, log loss | — |

## Rules every method follows

* **No evaluation labels in fitting or tuning.** Thresholds come from calibration data only; tune
  parameters (RAPS penalty, spatial window) on separate validation data.
* **Stated, tested guarantees.** Where a method has a guarantee, `tests/test_statistical.py` checks it by
  simulation. Where it has none (RC3P as implemented, SACP under block splits, ensemble summaries), the
  documentation says so and coverage must be measured.
* **No silent fallback.** Invalid inputs raise `ValueError`. Too few calibration examples give an infinite
  threshold (every label admitted), as the theory implies, not a smaller set.

## Scope

The [study replay](../study.md) covers three optional TensorFlow backbones, split and class-conditional
prediction, RC3P and SACP on DIAS and 6-Band, and from version 0.2.0 CREDIT, CreDE, Multi-CP and DAPM on nine
scenes. The [end-to-end pipeline](../pipeline.md) retrains every stage on one scene.

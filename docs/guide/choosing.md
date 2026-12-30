# Choosing a method

## Decision guide

```text
Do you only have probabilities from a fitted model?      → conformal_sets / clauq-run on saved arrays
Do you have a scikit-learn estimator and raw data?       → SplitConformalClassifier
Is coverage of every class required (rare classes)?
├── enough calibration examples per class (≥ 1/α − 1)?  → class-conditional (groups = one per class)
└── many classes, few examples each?                    → clustered, or RC3P (empirical only)
Are the examples pixels of one scene?                    → evaluate_scene / clauq-scene (APS or SACP)
Several heads or models that must all agree?             → multi_cp
Want to know where models disagree, not a guarantee?     → ensemble_report
```

## Scores

| Score | Sets tend to be | Use when |
|---|---|---|
| LAC | smallest on average; can be empty | efficiency matters most and the probabilities are reasonable |
| APS | larger, adaptive to hard examples | conditional coverage across easy and hard examples matters |
| RAPS | between LAC and APS | APS sets are too large because of a long tail of small probabilities |
| SAPS | close to RAPS, uses only the top probability | deep networks with poorly calibrated tail probabilities |

All four give the same marginal guarantee. They differ in **which** examples get large sets.
See [scores](../methods/scores.md).

## Guarantees in one table

| Method | Assumption | Guarantee |
|---|---|---|
| Split conformal (any score) | calibration and test exchangeable | \(1-\alpha \le P(Y\in C(X)) \le 1-\alpha+\frac{1}{n+1}\) (upper bound without ties) |
| Class-conditional | exchangeable within each class | \(P(Y\in C(X)\mid Y=k)\ge 1-\alpha\) for every \(k\) |
| Clustered | as above; clusters fitted on separate data | \(\ge 1-\alpha\) within each cluster; no per-class guarantee |
| RC3P (this implementation) | exchangeable | empirical: rank limits and thresholds share calibration data |
| Spatial / SACP | exchangeable pixels | as split conformal; spatial block splits break the assumption |
| Multi-CP | each head valid at \(\alpha/H\) | \(\ge 1-\alpha\) |
| Ensemble summaries | none | none |

"Coverage" is an average over calibration draws and test points. It is **not** a guarantee for a
particular example, nor for a single realised test set: with \(n_\text{test}\) points the standard error of
observed coverage is about \(\sqrt{\alpha(1-\alpha)/n_\text{test}}\), for example 0.016 for
\(\alpha=0.1\) and 365 points.

## Comparing methods

1. Check coverage first: overall and per class (`set_report(...)["class_coverage"]`). A method well below
   target on your data is not valid there, however small its sets.
2. Among valid methods, prefer smaller `mean_size` and fewer `empty_rate` sets. An empty set means
   "no label is plausible"; decide whether your application treats that as abstention or error.
3. Compare on the same calibration and test split ([how to save one](splits.md)). `clauq.pipeline.compare` and `clauq-run --method all`
   do this for six methods; `tools/benchmark_digits.py` repeats it over several splits.

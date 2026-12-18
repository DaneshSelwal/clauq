# Classification uncertainty with clauq

## Conformal sets

Use `clauq.conformal.conformal_sets(cal, y_cal, test, alpha=.05)` for a fixed classifier. With exchangeable calibration and future examples the marginal coverage target is 95%. The threshold is the calibration score at rank ceil((n+1)(1-alpha)). When this exceeds the sample count the threshold is infinite. A realized evaluation sample can fall below the target.

* LAC uses one minus the candidate probability.
* APS accumulates probabilities through the candidate's rank. RAPS adds a penalty after the regularization rank. SAPS uses the highest probability and a weighted rank.
* Scores are deterministic by default. Supply a seed to the array function to randomize the rank scores. Use an independent random seed for the data split.
* Pass one integer group per column via `groups` for group-specific thresholds. Use distinct groups for class-conditional calibration. Missing groups admit all their labels.
* `clauq.benchmark.clustered_sets` clusters average class probability profiles on half the calibration sample and fits thresholds on the other half. This adaptation makes no per-class guarantee.
* `multi_cp` takes arrays ordered by head, sample and class. It intersects the head sets using alpha divided by the number of heads. The union bound requires valid marginal guarantees for each head.

## Spatial scenes

The scene example starts with positive class labels and reserves zero for unlabelled pixels. Convert labels to zero-based probability columns before calibration. The default split targets 60%, 15%, 12.5% and 12.5% for training, validation, calibration and evaluation. Its guard removes training and validation centres whose patches contain held-out centres. Check class counts after applying the guard.

`spatial_scores` mixes each score with the mean of its surrounding scores. Apply it to the whole probability cube before selecting calibration and evaluation pixels. Spatial dependence and distribution shift can invalidate exchangeability. Treat observed coverage as empirical. Choose windows on validation data.

## Ensemble and posterior samples

Pass probabilities of shape (draws, samples, classes) to `clauq.ensemble.ensemble_report`. Total uncertainty is the entropy of the mean distribution. Aleatoric uncertainty is the mean entropy and epistemic uncertainty is the difference. Entropies are normalized by log(class count). Flip rate measures disagreement with the class of the mean. Credal sets retain labels whose maximum probability reaches the largest lower bound. These summaries carry no conformal coverage guarantee.

## Scope

The [study replay](study.md) covers three optional TensorFlow backbones, split and class-conditional prediction, RC3P and SACP on DIAS and 6-Band. CREDIT and DAPM training and the remaining notebook stages are outside this comparison.

## Scene output reference

`clauq.scene.evaluate_scene(p, labels, calibration, evaluation)` returns a map dictionary and a report. The CLI writes the same objects to disk.

| Array | Interpretation |
| --- | --- |
| prediction | Highest-probability class, numbered from 1 |
| sets | Boolean membership cube, one channel per class |
| set_size | Number of included candidates at each pixel |
| uncertain | True for zero or multiple candidates |

The uncertainty flag describes the conformal set. A singleton can disagree with the highest-probability class after smoothing. Zero in the reference labels means unknown ground truth. Each pixel still needs a valid probability vector.

For the default deterministic APS method, the two passes first collect calibration scores and then apply the fixed threshold. Reduce `--tile-rows` to limit intermediate score memory. The input cube and output maps remain in memory. The evaluation report includes class counts and coverage in probability-column order. Missing evaluation classes have null coverage. For the default APS score, use `--strength 0` to disable smoothing. Select smoothing parameters on validation data before measuring final coverage.

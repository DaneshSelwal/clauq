# API reference

| Module | Contents |
|---|---|
| [`clauq`](base.md) | the rule every method follows, `available_methods`, `get_method` |
| [`clauq.conformal`](conformal.md) | scores, thresholds, prediction sets, `SplitConformalClassifier`, clustered sets, Multi-CP, RC3P |
| [`clauq.ensemble`](ensemble.md) | entropy decomposition, bounds, credal sets, flip rate, CREDIT |
| [`clauq.spatial`](spatial.md) | spatial split, smoothed and SACP scores, scene prediction and evaluation |
| [`clauq.metrics`](metrics.md) | set and probability metrics |
| [`clauq.pipeline`](pipeline.md) | run settings, full runs from data to Excel, runs on saved probabilities, one saved split, method comparison |
| [`clauq.reporting`](reporting.md) | the Excel file and maps of a full run (optional `report` extra) |
| [`clauq.models`](models.md) | study models, training, multi-head models and DAPM (optional TensorFlow) |

## Methods by name

| Name | Class | Fitted on |
|---|---|---|
| `lac`, `aps`, `raps`, `saps` | `conformal.LAC`, `APS`, `RAPS`, `SAPS` | probabilities (n, K) and labels |
| `class_conditional`, `clustered`, `rc3p` | `conformal.ClassConditional`, `Clustered`, `RC3P` | probabilities (n, K) and labels |
| `multi_cp` | `conformal.MultiCP` | probabilities (heads, n, K) and labels |
| `split_classifier` | `conformal.SplitConformalClassifier` | inputs and labels of a scikit-learn classifier |
| `ensemble`, `flip_rate` | `ensemble.EnsembleUncertainty`, `FlipRate` | draws (members, n, K) |
| `credit` | `ensemble.Credit` | the outputs of a CREDIT student |
| `smoothed`, `sacp` | `spatial.SmoothedConformal`, `SACP` | a scene (H, W, K) and a label map |
| `dapm` | `models.dapm.DAPM` | image patches, labels and unlabelled target patches |

## Import paths that moved in 0.3.0

The old paths still work and give a `DeprecationWarning`.

| Old | New |
|---|---|
| `clauq.benchmark.compare` | `clauq.pipeline.compare` |
| `clauq.benchmark.clustered_sets` | `clauq.conformal.clustered_sets` |
| `clauq.scene` | `clauq.spatial` |
| `clauq.training` | `clauq.models.training` |
| `clauq.multihead` | `clauq.models.multihead` |
| `clauq.dapm` | `clauq.models.dapm` |

Conventions: probability arrays have classes on the last axis and rows summing to one; labels are integers
0 … K−1 in the array functions and 1 … K (0 unlabelled) in scene label maps; masks are boolean arrays
with one value per class. Inputs are validated and invalid ones raise `ValueError`.

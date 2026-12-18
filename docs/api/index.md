# API reference

| Module | Contents |
|---|---|
| [`clauq.conformal`](conformal.md) | scores, thresholds, prediction sets, `SplitConformalClassifier`, Multi-CP, RC3P |
| [`clauq.metrics`, `clauq.benchmark`](metrics.md) | set and probability metrics, six-method comparison, clustered calibration |
| [`clauq.ensemble`](ensemble.md) | entropy decomposition, bounds, credal sets |
| [`clauq.spatial`, `clauq.scene`](spatial.md) | spatial split, smoothed and SACP scores, scene prediction and evaluation |
| [`clauq.models`](models.md) | AlexNet, GFNet and ViT-UNet (optional TensorFlow) |

Conventions: probability arrays have classes on the last axis and rows summing to one; labels are integers
0 … K−1 in the array functions and 1 … K (0 unlabelled) in scene label maps; masks are boolean arrays
with one value per class. Inputs are validated and invalid ones raise `ValueError`.

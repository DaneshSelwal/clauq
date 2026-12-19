# Changelog

## 0.1.0 (2026-12-19)

* Fit conformal classifiers and compare six methods from saved probabilities (LAC, APS, RAPS, SAPS,
  class-conditional and clustered).
* Compute ensemble uncertainty, multi-head sets and spatial prediction maps.
* Build AlexNet, GFNet and ViT-UNet with optional TensorFlow support or predict scenes with a custom classifier.
* Replay DIAS and 6-Band with RC3P and randomized SACP, with optional separate SACP thresholds per class.
* Monte-Carlo tests of the coverage guarantees (`tests/test_statistical.py`).
* `clauq.__version__` and `--version` on both command-line tools.
* Documentation website with theory pages, bibliography, credits and a per-module API reference; logo.
* Repeated-split benchmarks, package checks and a release workflow for GitHub releases and PyPI.

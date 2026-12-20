# Changelog

## Unreleased

* DAPM (`clauq.dapm`): a variational latent space with domain alignment and label diffusion on a frozen
  backbone, sampling, flip-rate uncertainty, and loading of the study's weights (stages 08 to 10).
* CREDIT and CreDE: `credit_targets`, `credit_uncertainty` and `flip_rate` in `clauq.ensemble`, and
  `credal_sets(check=False)` for learned bounds (stages 04 and 05).
* Study training recipes (`clauq.training`): baselines, five-member ensembles and CREDIT students (stages 00, 03, 04).
* Seven-head study models (`clauq.multihead`) that load the study's checkpoints (stage 06).
* Multi-CP study protocol: score rounding, a seeded calibration hold-out and the reference RAPS variant
  (stage 07). `smooth_probabilities` for spatial Multi-CP (stage 11).
* Clustered CP can group classes by mean feature embeddings (`features=`).
* `tools/replay_dapm.py` and `tools/replay_stages.py` recompute stages 04, 05, 07, 09, 10 and 11 from the
  study's checkpoints.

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

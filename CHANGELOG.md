# Changelog

## 0.4.0 (2027-01-02)

Released on GitHub only. PyPI still has 0.3.0.

* New: `clauq-run settings.yaml` goes from the data files to an Excel file in one command: it loads the data, splits
  once, scales, trains the networks, runs all methods on the same split and writes tables, maps and the workbook.
  `PipelineConfig` and `run_pipeline` do the same from Python. A run can continue, be trained in parts, and start from
  the saved probabilities of any network. It works for images (patches) and for tables with scikit-learn classifiers.
  See "From data to Excel" in the docs.
* Fixed: DAPM training could overflow on a backbone with large activations and then give the same answer for every
  pixel. The encoder's log-variance is now limited to `max_logvar=10`. Saved models are loaded as they were trained.
  `DAPM.fit` raises an error if the loss is not finite, and a run no longer saves a training step with values that are
  not finite.
* Fixed: a CREDIT student could learn a lower bound of 0 for a rare class that it predicts well, so that the class was
  never in a credal set. `train_credit(bounds="around_mean")` builds both bounds around the class probabilities and
  trains them with cross-entropy. A full run (`clauq-run settings.yaml`) does this by default;
  `credit_bounds: separate` gives the study's student. `train_credit` itself still defaults to the study's student.
* New extras: `clauq[report]` (pandas, openpyxl, matplotlib, PyYAML) and `clauq[all]` (also TensorFlow). The core still
  needs only NumPy, SciPy and scikit-learn. `clauq-run file.npz` works as before.
* Every dependency has an upper version limit, so pip does not install a release that was not tested. NumPy stays
  below 2.6: TensorFlow 2.22 does not load with NumPy 2.6.0.
* Dr. Mahesh Pal is listed as co-author.
* New: `clauq.pipeline.split_labels` makes one stratified train, validation, calibration and test split.
  `LabelSplit.save` and `load_split` keep it in one file with a checksum, so every model and method can use the same
  samples. Loading fails if the file was changed or belongs to other labels.
* `clauq.pipeline.compare` returns a dict that also has `table()`: one row per method with accuracy, coverage, lowest
  class coverage, mean set size and the number of samples with one class, several or none. The new option `scene`
  also counts the pixels of a whole scene. The report itself is unchanged.

## 0.3.0 (2026-12-27)

Fixes and a clearer layout. A new check on GitHub Actions compares every method with 0.2.0 on small seeded data, and
all results are identical. For ensemble and CREDIT training this holds on one CPU thread. On several threads training
does not repeat exactly in 0.2.0 or in this version: repeated runs differ by up to about 3e-6 in the probabilities.

* The code is grouped into `conformal`, `ensemble`, `spatial`, `metrics`, `pipeline` and `models`.
* Every method is now also a class with the same calls: `fit`, `predict`, `predict_proba`, `predict_set` and
  `predict_result`. `clauq.available_methods()` lists them and `clauq.get_method(name)` builds one.
* A new method takes one class. See "Adding a method" in the docs.
* `RunConfig` holds the checked settings of a run, for `run_pipeline` and `clauq-run`. The command also takes
  `class_conditional`, `clustered` and `multi_cp`, and the options `--param`, `--bins`, `--output` and `--config`.
* Fixed: `clauq-run` reports wrong settings, such as an alpha outside 0 to 1, as a usage error instead of a traceback.
* Tests: one file per area, and a test that every method follows the rule. The TensorFlow tests now run on every push.

Moved. The old imports still work but give a `DeprecationWarning`:

* `clauq.benchmark`: `compare` is in `clauq.pipeline`, `clustered_sets` in `clauq.conformal`.
* `clauq.scene` is in `clauq.spatial`.
* `clauq.training`, `clauq.multihead` and `clauq.dapm` are in `clauq.models`.

Nothing was removed.

## 0.2.0 (2026-12-23)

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
  study's checkpoints; verified on Kaggle T4 for nine scenes (stages 04, 05 and 10 exact, the randomized
  stages within seed variation).
* `train_credit(learning_rate=...)` and `CREDIT_LEARNING_RATE`: the study trained the CREDIT students at 1e-4
  on Indian Pines and Pavia University and at 3e-4 elsewhere.
* `tools/run_end_to_end.py` retrains and analyses every stage on one scene; Indian Pines finished all 30
  steps on a T4. New docs page: End-to-end pipeline.
* GPU test suite: 56 passed on a Kaggle T4.

Known gaps:

* Pavia Centre was not checked: the study archive has no checkpoints for it.
* ViT CREDIT retrained on Indian Pines: the study's saved model reaches 72.9% accuracy; six retrained seeds
  average 67.1% (range 63.7% to 74.0%).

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

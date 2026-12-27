# End-to-end pipeline

`tools/run_end_to_end.py` runs the whole study on one scene with clauq alone. It trains every model from
scratch and then runs every analysis, for AlexNet, GFNet and ViT-UNet:

| Stage | What runs | clauq functions |
|---|---|---|
| 00 | Train the backbone (100 epochs, study recipe) | `models.training.train_backbone` |
| 01 | Split CP: LAC, APS, RAPS, SAPS, class-conditional, clustered | `pipeline.compare` |
| 02 | Whole-scene APS and SACP maps | `spatial.predict_scene`, `spatial.evaluate_scene` |
| 03 | Five-member ensemble | `models.training.train_ensemble` |
| 04 | CREDIT student distilled from the ensemble | `ensemble.credit_targets`, `models.training.train_credit` |
| 05 | CreDE: ensemble entropy decomposition and credal sets | `ensemble.ensemble_report` |
| 06 | Seven-head model | `models.multihead.train_multihead` |
| 07, 11 | Multi-CP and spatial Multi-CP (windows 3, 5, 7, 9) | `conformal.multi_cp`, `spatial.smooth_probabilities` |
| 08 | DAPM on the frozen backbone | `models.dapm.DAPM.fit` |
| 09 | DAPM label-diffusion sampling and flip rate | `models.dapm.DAPM.sample`, `ensemble.flip_rate` |
| 10 | Split, class-conditional, RC3P, clustered and RAPS CP on the DAPM latent | `conformal`, `conformal.clustered_sets` |

The split is `spatial.spatial_split(labels)`, the same spatial blocks as the study. Every result is written
to `result.json` as soon as its stage finishes, and a failing stage is recorded without stopping the rest.

## Run it

It needs a GPU. Indian Pines, the smallest study scene (145 × 145 pixels, 220 bands, 16 classes), takes about
2.5 hours on one NVIDIA T4.

```sh
python -m pip install -e ".[models]"
# data/indian_pines must hold Indian_pines.mat and Indian_pines_gt.mat (the uncorrected 220-band scene)
python tools/run_end_to_end.py indian_pines data/indian_pines runs/e2e
```

The first argument is any scene that `tools/replay_scene.py` knows: `dias`, `6_band`, `372_band`,
`achla_multi_temporal`, `hisar_3mts`, `hissar_25`, `indian_pines`, `multispectral` or `pavia_university`.

## Result on Indian Pines

The run below was made on a Kaggle T4 in December 2026 and finished all 30 steps (10 per model) without an
error. Because GPU training is not bit-for-bit repeatable, retrained models do not reproduce the study's
numbers exactly. The study column gives its published value for comparison. The target coverage is 95%.

| Check | AlexNet | GFNet | ViT-UNet | Study (AlexNet / GFNet / ViT) |
|---|---:|---:|---:|---|
| 03 ensemble accuracy | 0.428 | 0.720 | 0.702 | members 0.36–0.41 / 0.71–0.74 / 0.67–0.72 |
| 01 split CP (LAC) coverage | 0.970 | 0.962 | 0.941 | 0.947 / 0.957 / 0.955 |
| 02 SACP (window 3) coverage | 0.969 | 0.971 | 0.929 | 0.959 / 0.971 / 0.951 |
| 04 CREDIT accuracy | 0.442 | 0.741 | 0.622 ¹ | 0.439 / 0.736 / 0.729 |
| 05 CreDE credal coverage | 0.657 | 0.800 | 0.877 | 0.677 / 0.799 / 0.904 |
| 05 CreDE mean set size | 2.98 | 1.38 | 3.63 | 3.40 / 1.37 / 3.83 |
| 07 Multi-CP (RAPS) coverage | 0.978 | 0.991 | 1.000 | 0.997 / 0.984 / 0.994 |
| 08 DAPM accuracy | 0.356 | 0.702 | 0.660 | 0.384 / 0.718 / 0.643 |
| 10 split CP on the DAPM latent, coverage | 0.944 | 0.972 | 0.949 | 0.926 / 0.970 / 0.977 |

¹ Known gap. This run trained the ViT student at learning rate 3e-4. The study's Indian Pines notebook
used 1e-4, which clauq now selects automatically (`models.training.CREDIT_LEARNING_RATE`). With 1e-4, six
retrained students (two ensembles × three seeds) reached 0.637, 0.640, 0.643, 0.671, 0.696 and 0.740:
mean 0.671, against 0.729 for the study's saved model, which clauq evaluates exactly. One seed exceeds the
study, but the mean is about 0.06 lower and we found no other recipe difference. Expect a wide seed-to-seed
spread when retraining the ViT student on this scene.

Multi-CP sets are nearly full on this scene (11 to 15 of 16 classes), as they were in the study: seven heads
calibrated at α/7 each leave little room on a scene with this few calibration pixels per class.

ViT whole-scene coverage (02) fell to 0.93, below the 95% target. Calibration and evaluation pixels lie in
different spatial blocks, so they are not exchangeable and the guarantee does not strictly hold; the study's
own class-conditional and RC3P results show the same kind of shortfall.

## Replaying the study's own checkpoints

To reproduce the study's numbers exactly, load its trained checkpoints instead of retraining. See
[Replaying the study](study.md): with the study's checkpoints, stages 04, 05 and 10 matched exactly on all
nine scenes that have checkpoints, and the randomized stages 07, 09 and 11 and RAPS matched within their
seed-to-seed variation.

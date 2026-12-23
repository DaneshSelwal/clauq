# Replaying the study

We restored six trained checkpoints and ran inference on the original [DIAS](https://www.kaggle.com/datasets/daneshselwal/dias-dataset-k01) and [6-Band](https://www.kaggle.com/datasets/daneshselwal/dias-6-bands-data) scenes. The reference is the [v2 classification study](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/tree/736d6f6d22a9f49a084c889ede52ef1b979f584d). No models were retrained.

## What matched

The comparison covers 6,745 evaluation pixels on DIAS and 2,164 on 6-Band. All four pixel partitions matched the source notebooks coordinate by coordinate. Each row below gives empirical coverage in percent for a 95% target.

| Scene | Model | Split | Class-conditional | RC3P | SACP 3 | SACP 5 | SACP 7 | SACP 9 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DIAS | AlexNet | 97.82 | 91.73 | 90.84 | 97.08 | 96.87 | 96.29 | 96.12 |
| DIAS | GFNet | 95.74 | 93.42 | 93.70 | 95.91 | 95.74 | 96.01 | 95.91 |
| DIAS | ViT | 95.21 | 94.41 | 94.63 | 94.99 | 94.91 | 94.83 | 94.83 |
| 6-Band | AlexNet | 97.04 | 94.36 | 94.04 | 96.44 | 96.53 | 97.18 | 96.90 |
| 6-Band | GFNet | 95.79 | 96.21 | 96.95 | 96.30 | 96.44 | 95.52 | 95.24 |
| 6-Band | ViT | 95.43 | 96.95 | 96.86 | 95.52 | 95.43 | 95.47 | 95.33 |

All 42 comparisons matched the published coverage, average set size, singleton rate and empty rate. All 315 per-class coverage values matched. The largest absolute SACP threshold difference was below 0.0000004. For identical probability arrays we also compared RC3P and SACP evaluation masks against the notebook functions. Published aggregate agreement alone cannot establish pixel-level identity with the original training run.

Download [overall results](results/comparison.csv) and [per-class results](results/classwise.csv). Class IDs in the CSVs start at zero. The old coverage column uses the deterministic APS smoother on the corrected split. All 24 of those SACP coverage values differed from the published values.

## Two ways to handle class coverage

The study's SACP uses a single threshold, then measures coverage separately for each class. It draws one random number per pixel in row-major order with seed 42, mixes APS scores with their neighbourhood mean at strength 0.5, and replicates edge pixels. The new `sacp` option computes the whole scene in memory. The existing tiled `aps` option remains deterministic.

For a separate experiment, `--class-conditional` fits one threshold per class. On 6-Band ViT with a 3×3 window, class ID 6 improved from 23/68 to 57/68 covered pixels. Mean set size increased from 2.58 to 3.01 labels and overall coverage moved from 95.52% to 95.43%. The minimum class coverage increased in all 24 window and model combinations. Average set size grew in 16. See the [experimental results](results/conditional.csv).

Only 30 of 42 original overall scores reached 95%. Spatial dependence can invalidate exchangeability. Treat these as observed results on two fixed splits. RC3P here follows the notebook's calibration-only rank search. It uses the same calibration data for selecting rank limits and fitting thresholds. These checks do not establish a new guarantee. The later replays below extend them to the other stages and scenes.

## All stages on nine scenes

In version 0.2.0 `tools/replay_stages.py` and `tools/replay_dapm.py` load the study's CREDIT, ensemble,
seven-head and DAPM checkpoints and recompute stages 04, 05, 07, 09, 10 and 11. They ran on Kaggle T4 GPUs for
DIAS, 6-Band, 372-Band, Achla, Hisar-3, Hissar-25, Indian Pines, ETM-108 (multispectral) and Pavia University.

* Stages 04 (CREDIT), 05 (CreDE) and 10 (CP on the DAPM latent) matched the study's tables exactly, apart from
  one CreDE pixel out of 623,166 on 372-Band GFNet and a 2e-5 float difference in stage 10 on Hisar-3.
* Stages 07 and 11 (Multi-CP), 09 (label-diffusion sampling) and RAPS use random draws, so they match only
  within seed-to-seed variation. For example, 6-Band AlexNet stage 09 gave 0.7496 accuracy against 0.7498, and
  its RAPS coverage differed by two test pixels. On Achla, Multi-CP set size varied by up to 0.5 classes
  across six seeds.
* CREDIT NLL is computed like the study's, with `sklearn.metrics.log_loss` on float32 output.

The 6-Band AlexNet DAPM run uses the intact baseline checkpoint from the study's Kaggle run
`daneshjangra/cla29-11-2026-05-34` (SHA-256 in the section below), because the copy on Hugging Face is damaged.

### Known gaps

* **Pavia Centre was not checked.** The study archive has no checkpoints for it.
* **ViT CREDIT retrained on Indian Pines** averages 0.671 accuracy over six seeds (range 0.637 to 0.740)
  against 0.729 for the study's saved model. The saved model itself replays exactly. See the
  [end-to-end pipeline](pipeline.md).

## Run the replay

Use a clean environment with Python 3.12 or 3.13. The GPU inference run used TensorFlow 2.21.0. The GFNet example downloads and verifies the inputs in a fresh folder. For other models unpack the matching Kaggle dataset and download the corresponding baseline checkpoint from the [model archive](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification/tree/b867e87afa2c645af76cd524ef7ce7fc67c59712/examples).

```sh
python -m pip install -e ".[models]"
python tools/fetch_study.py dias data/dias
python tools/replay_scene.py dias GFNet runs/dias-gf --data data/dias --weights data/dias/GFNet_best.keras
python tools/replay_scene.py dias GFNet runs/again --cache runs/dias-gf/scene.npz
```

For 6-Band use `6_band` as the dataset. DIAS uses per-band 2nd and 98th percentile clipping, and 6-Band uses per-band min-max scaling. Input patches use edge padding. The tool saves per-class coverage, counts and overall metrics in `metrics.json`. Keep the original class order. Reuse the split used during training when applying the library to other checkpoints.

The 6-Band AlexNet best checkpoint in the linked Hugging Face revision failed ZIP validation. We used `baseline/models/AlexNet_CNN_best.keras` from the [original Kaggle run](https://www.kaggle.com/code/daneshjangra/cla29-11-2026-05-34/output) with SHA-256 `b25b91ff1073eb04df011e974a54fa5c9e91e249cacb2ccb6a623415de8afc0f`. The other five files matched their Hugging Face SHA-256 values.

## Built-in and custom classifiers

```python
from clauq.models import build_model
from clauq.spatial import predict_scene

model = build_model("GFNet", (9, 9, 65), 8, weights="GFNet_best.keras")
p = predict_scene(model, normalized_image)
```

Choose `AlexNet`, `GFNet` or `ViT` for ViT-UNet. Omit weights for an uncompiled, randomly initialized model. The builders adapt the Apache-2.0 stage 00 code and use a serializable token slice in ViT.

For a custom model, pass a callable that accepts batches of shape (N, 9, 9, bands) and returns class probabilities of shape (N, classes). Estimators with `predict_proba` receive flattened patches. Apply any required preprocessing first and map column zero to scene label one. If your own model already produces a complete probability cube, call `evaluate_scene` directly with your disjoint calibration and evaluation masks.

### Compare a custom classifier with the study models

Use the same held-out pixels, class order and target for each classifier. The example takes one probability cube so all three methods see identical predictions. The scene interface uses labels 1 through C, while the array interface uses indices 0 through C−1.

```python
from clauq.spatial import predict_scene
from clauq.scene import evaluate_scene
from clauq.conformal import rc3p_sets
from clauq.metrics import set_report


def compare_scene(p, labels, calibration, evaluation):
    results = {}
    for name, separate in [("SACP", False), ("SACP per class", True)]:
        _, report = evaluate_scene(
            p, labels, calibration, evaluation,
            method="sacp", window=3, alpha=0.05, seed=42,
            class_conditional=separate,
        )
        results[name] = report["prediction_sets"]
    sets = rc3p_sets(
        p[calibration], labels[calibration] - 1, p[evaluation], alpha=0.05
    )
    results["RC3P"] = set_report(labels[evaluation] - 1, sets, alpha=0.05)
    return results


p = predict_scene(my_classifier, normalized_image, patch_size=9)
for name, metrics in compare_scene(p, labels, calibration, evaluation).items():
    print(name, metrics["coverage"], metrics["mean_size"], metrics["class_coverage"])
```

Replace `my_classifier` with the built-in `model` above to evaluate GFNet. If a custom network returns logits, apply softmax over classes in its prediction function before passing the probabilities to clauq.

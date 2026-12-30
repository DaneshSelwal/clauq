# Training the study models

`clauq.models.training` and `clauq.models.multihead` reproduce the study's training recipes for the three patch
classifiers (AlexNet, GFNet and ViT-UNet). Each runs 100 epochs with batches of 128 patches.

| Stage | Function | Recipe |
|---|---|---|
| 00 baseline | `train_backbone` | AlexNet: Adagrad, cosine learning rate 0.02 → 0.005, unshuffled, best validation accuracy. GFNet/ViT: AdamW (weight decay 1e-4, clipnorm 1), cosine 3e-4 → 1.5e-5, label smoothing 0.05, best validation loss |
| 03 ensembles | `train_ensemble` | Same recipes, five members with seeds 43–47, final weights |
| 04 CREDIT | `train_credit` | Fresh backbone with four heads, see [CREDIT](../methods/credal.md) |
| 06 multi-head | `clauq.models.multihead.train_multihead` | Seven softmax heads on one trunk, all trained on the same labels. AlexNet: Adagrad, cosine 0.02 → 0.005. GFNet/ViT: Adam, cosine 6e-4 → 1e-7. Unshuffled, best validation accuracy of head 1 |
| 08 DAPM | `clauq.models.dapm.DAPM.fit` | See [DAPM](../methods/dapm.md) |

```python
from clauq.models.training import train_backbone, train_ensemble

model = train_backbone("GFNet", x_train, y_train, (x_val, y_val), num_classes=8)
members = train_ensemble("GFNet", x_train, y_train, (x_val, y_val), num_classes=8)
```

To train them on your own scene and get all results in one Excel file, see [From data to Excel](end-to-end.md).

The study's split is `clauq.spatial.spatial_split(labels)`, whose train and validation masks give the
training data.

!!! warning "Reproducibility"
    GPU training is not bit-for-bit repeatable, so retraining gives models that differ from the study's.
    CPU training on several threads is not either: in small test runs with a fixed seed and TensorFlow's
    deterministic operations, ensemble and CREDIT probabilities differed by up to about 3e-6 between runs, in
    0.2.0 and in 0.3.0 alike. On one thread (`TF_NUM_INTRAOP_THREADS=1`, `TF_NUM_INTEROP_THREADS=1`,
    `OMP_NUM_THREADS=1`) all repeats were identical.
    To reproduce the study's numbers exactly, load its checkpoints (see the [replay page](../study.md)).
    The study's own multi-head checkpoints load with `clauq.models.multihead.load_multihead`.

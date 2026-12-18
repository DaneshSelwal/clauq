# Spatial scenes

Run `python examples/scene.py` for a self-contained simulated scene. For a trained classifier, save the full
scene probabilities and the original held-out masks.

```python
import numpy as np

np.savez("scene.npz", probabilities=p, labels=labels,
         calibration=masks["calibration"], evaluation=masks["evaluation"])
```

Use a probability cube of shape (height, width, classes). The label map uses 1 through C in column order and
0 for unlabelled pixels. Each mask is a boolean grid of the same height and width. Keep training pixels out
of both masks.

```sh
clauq-scene scene.npz results --window 5 --alpha 0.05
```

Open `results/report.json` for held-out metrics and `results/maps.npz` for the full-scene maps. Choose a new
directory for each run.

## From image to probabilities

```python
from clauq.spatial import predict_scene, spatial_split
from clauq.scene import evaluate_scene

masks = spatial_split(labels, block=10, patch=9, random_state=42)
p = predict_scene(model, normalized_image, patch_size=9)   # model: Keras, callable or predict_proba
maps, report = evaluate_scene(p, labels, masks["calibration"], masks["evaluation"],
                              method="sacp", window=3, alpha=0.05)
```

`spatial_split` assigns 10 × 10 blocks to training, validation, calibration and evaluation (targets 60 %,
15 %, 12.5 %, 12.5 % per class) and removes training and validation pixels whose patch would contain a
held-out pixel. Train the model only on the training mask. Check the class counts after the guard.

## Output reference

| Array | Interpretation |
| --- | --- |
| prediction | Highest-probability class, numbered from 1 |
| sets | Boolean membership cube, one channel per class |
| set_size | Number of included candidates at each pixel |
| uncertain | True for zero or multiple candidates |

The uncertainty flag describes the conformal set. A singleton can disagree with the highest-probability
class after smoothing. Zero in the reference labels means unknown ground truth. Each pixel still needs a
valid probability vector.

For the deterministic methods, two passes first collect calibration scores and then apply the fixed
threshold. Reduce `--tile-rows` to limit intermediate memory; the input cube and output maps remain in
memory. `sacp` computes the whole scene at once. The report includes class counts and coverage in
probability-column order; missing evaluation classes have null coverage. Select the window and strength
on validation data before measuring final coverage. The theory is on the
[spatial scores](../methods/spatial.md) page.

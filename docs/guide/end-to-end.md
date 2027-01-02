# From data to Excel

One settings file and one command do everything: load the data, split it once, scale it, train the networks, run all
methods on the same split, and write tables, maps and an Excel file.

```sh
python -m pip install "clauq[all] @ git+https://github.com/DaneshSelwal/clauq@v0.4.0"
```

`clauq[report]` is enough without TensorFlow, for scikit-learn classifiers or saved probabilities.

## A complete example

```yaml
# settings.yaml
data: scene.mat              # image (height, width, bands): NPY, NPZ, MAT or CSV
labels: labels.mat           # label map (height, width)
unlabelled: 0
class_names: {1: Water, 2: Forest, 3: Urban}
scaling: percentile          # 2nd and 98th percentile of the training pixels
patch_size: 9
sizes: [0.6, 0.15, 0.125, 0.125]   # train, validation, calibration, test
seed: 42
networks: [AlexNet, GFNet, ViT]
epochs: 100
methods:
  SplitCP: lac
  CCP: class_conditional
  RC3P: rc3p
  SACP 5: {method: sacp, window: 5}
alpha: 0.05
output_dir: results
```

```sh
clauq-run settings.yaml
```

The same from Python:

```python
from clauq.pipeline import PipelineConfig, run_pipeline

result = run_pipeline(PipelineConfig(
    data="scene.mat", labels="labels.mat", scaling="percentile",
    networks=["AlexNet", "GFNet", "ViT"], epochs=100,
    methods={"SplitCP": "lac", "CCP": "class_conditional", "RC3P": "rc3p"},
    alpha=0.05, output_dir="results",
))
result.metrics        # one row for each network, model and method
```

`PipelineConfig.from_file("settings.yaml")` reads the file. Paths are relative to the folder you run in. Wrong
settings are reported before any data is read, and missing packages before any training. All settings are listed under
[`PipelineConfig`](../api/pipeline.md).

## What it writes

| File | Content |
|---|---|
| `results.xlsx` | sheets `settings`, `split`, `metrics`, `accuracy`, `class_coverage`, `confusion`, `uncertainty` and `notes`, which explains the columns |
| `metrics.csv` | one row for each network, model and method: coverage, lowest class coverage, set size, counts of one, several and no class for the test samples and the whole image, `status` |
| `accuracy.csv`, `class_coverage.csv`, `confusion.csv`, `uncertainty.csv`, `split.csv` | the other tables, one file each |
| `maps/*.png` | labels, prediction and the result of each method; white means no class, black several classes |
| `split.npz`, `scaling.npz`, `config.json` | the split with its checksum, the scaling limits, all settings and versions |
| `steps/` | models, training histories, probabilities and prediction sets for every pixel, one folder for each step |

Classes are named by their label in your data. If one method or network fails, the others still finish and `status`
shows the error.

## More than one model per network

`models` says what to train for each network. Every method runs on each model whose output it takes.

| `models` | Trains | Methods |
|---|---|---|
| `baseline` | the network | `lac`, `aps`, `raps`, `saps`, `class_conditional`, `clustered`, `rc3p`, `sacp`, `smoothed` |
| `ensemble` | `members` networks with different seeds | `ensemble` (entropy split, credal sets), `flip_rate` |
| `credit` | a CREDIT student of the ensemble ([bounds](../methods/credal.md#bounds-that-agree-with-the-prediction): `credit_bounds`) | `credit` |
| `multihead` | one network with `heads` outputs | `multi_cp` |
| `dapm` | DAPM on the frozen baseline | those of `baseline`, and `flip_rate` and `ensemble` on its draws |

`models` inside a method limits it, and `smooth` first smooths the probabilities over a window:

```yaml
models: [baseline, ensemble, multihead]
methods:
  RAPS: {method: raps, penalty: 0.05}
  Multi-CP: {method: multi_cp, score: raps}
  Multi-CP, smoothed: {method: multi_cp, score: raps, smooth: 5}
  CreDE: {method: ensemble, models: ensemble}
```

## Stop and continue

Every training step and method is saved when it is finished. Run the same command again to continue. A saved step is
used only if the data, the split, the settings and the steps it builds on are the same. If a trained network was made
with other settings, the run stops with an error that names the difference. Methods are simply run again.

Long training can be divided. Each part trains only what it names and stops:

```sh
clauq-run settings.yaml --part AlexNet
clauq-run settings.yaml --part ViT/ensemble_1 --part ViT/ensemble_2
clauq-run settings.yaml        # trains what is missing, then all methods and the Excel file
```

If the parts ran on other machines, list their output folders:

```yaml
continue_from: [part_1/results, part_2/results]
```

A network that is interrupted in the middle of its training starts again from its first epoch.

## Your own network

Save its class probabilities for every pixel, (height, width, classes), with the classes in label order. Everything
after the training then works as for the built-in networks:

```yaml
networks: []
probabilities:
  My network: my_probabilities.npz
```

!!! warning "Train it on the same split"
    clauq cannot see how such a network was trained. Make the split first with
    [`split_labels`](splits.md), train on its training samples only, and give the file as `split_file`. If the
    network has seen calibration or test samples, the coverage means nothing.

## Tables

`data` can be a CSV file with one row per sample, and `labels` one of its columns. Networks are then scikit-learn
classifiers, by class name:

```yaml
data: samples.csv
labels: class
features: [red, green, blue, nir]
scaling: standard
networks:
  Forest: {model: RandomForestClassifier, n_estimators: 300}
  Logistic: {model: LogisticRegression, max_iter: 1000}
methods: [lac, aps, class_conditional]
```

These classifiers also work on images; each patch is then flattened to one row.

## Limits

* The split is random. In an image, neighbouring pixels fall into different sets and their patches overlap, so the
  results describe this scene and not a new area. To split by blocks, make the masks with
  [`spatial_split`](../api/spatial.md) and use the functions directly.
* The whole image is held in memory. GeoTIFF files have to be saved as NPY or MAT first.
* GPU training does not repeat exactly ([details](training.md)).

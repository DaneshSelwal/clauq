# One split for every model

A comparison is only fair if every model and every method uses the same samples. Split the labels once, save the
split, and load that file everywhere.

```python
import numpy as np
from clauq.pipeline import split_labels

labels = np.load("labels.npy")           # (height, width), 0 = unlabelled
split = split_labels(labels, seed=42)    # 60 % train, 15 % validation, 12.5 % calibration, 12.5 % test
split.save("split.npz")
print(split.sizes, split.checksum)
```

`sizes` takes other shares, or exact sample counts such as `sizes=(10343, 2586, 2155, 2155)`. `unlabelled` names the
label value to leave out. If every sample is labelled, for example with classes numbered from 0, pass
`unlabelled=None`; otherwise class 0 would be left out.

## Use it

```python
from clauq.pipeline import compare, load_split

split = load_split("split.npz", labels)
rows, cols = np.unravel_index(split.train, labels.shape)   # pixels to train on
y_train = split.y("train")                                 # their classes, from 0

# p: class probabilities of the trained model for every pixel, (height, width, classes)
report = compare(*split.held_out(p), alpha=0.05,
                 methods=("lac", "class_conditional", "rc3p"), scene=p)
report.table()
```

`table()` gives one row per method; `pandas.DataFrame(report.table())` shows it as a table:

| Column | Meaning |
|---|---|
| `accuracy` | share of test samples whose most probable class is right |
| `coverage` | share of test samples whose set holds the true class |
| `lowest_class_coverage`, `lowest_class` | the class with the lowest coverage, numbered from 0 |
| `mean_set_size` | average number of classes in a set |
| `one`, `several`, `none` | test samples whose set has one class, more than one, or none |
| `scene_one`, `scene_several`, `scene_none` | the same for every pixel, if `scene` is given |

`compare` takes every method that works on class probabilities: `lac` (SplitCP with the LAC score), `aps`, `raps`,
`saps`, `class_conditional` (CCP), `clustered` and `rc3p`. The report also holds the calibration error, Brier score,
log loss and the coverage of each class.

## What is checked

* The four sets never overlap, and together they hold every labelled sample.
* `load_split` raises `ValueError` if the file was changed or is damaged. With `labels` it also checks that the split
  was made for exactly these labels.
* `split.checksum` covers the labels, the four sets and the seed. Write it down with your results and pass it as
  `load_split(path, checksum=...)` to be sure that a later run uses the same split. The checksum finds mistakes; it
  is not a signature.

Keep the file rather than the seed. The seed gives the same split only while scikit-learn's `train_test_split` draws
the same samples.

!!! warning "Neighbouring pixels"
    This is a random split of single samples. In an image, a test pixel often lies next to a training pixel, and the
    patches cut around them overlap. Accuracy and coverage can then look better than they would in a new area. Use
    [`spatial_split`](../api/spatial.md) to split by blocks and keep patches of different sets apart. It returns
    masks, which can be used with `compare` directly: `compare(p[masks["calibration"]], ...)`.

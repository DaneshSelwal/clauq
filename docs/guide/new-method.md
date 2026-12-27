# Adding a method

A method is one class. Once it sets a `name`, `clauq.get_method`, `clauq.available_methods`,
`clauq.pipeline.compare`, `clauq-run --method` and the contract tests find it. There is no list to edit.

## A method on saved probabilities

Derive from `CalibratedMethod` and write `compute_sets`. The base class checks the input, stores the
calibration data and builds the result.

```python
import numpy as np
from clauq import CalibratedMethod
from clauq.conformal import prediction_sets


class Margin(CalibratedMethod):
    """Split conformal sets from the gap to the largest probability."""

    name = "margin"

    def __init__(self, *, power=1.0):
        self.power = power

    def compute_sets(self, cal, y_cal, test, alpha):
        def score(p):
            return (p.max(axis=1, keepdims=True) - p) ** self.power

        return prediction_sets(score(cal), y_cal, score(test), alpha)
```

It can be used at once:

```python
from clauq import get_method

result = get_method("margin", power=2).fit(p_cal, y_cal).predict_result(p_test, alpha=0.1)
result.sets, result.prediction, result.uncertainty["set_size"]
```

To add it to clauq, save the class in a new file in `src/clauq/conformal/`, `src/clauq/ensemble/` or
`src/clauq/spatial/`. Every file there is searched, so `clauq-run predictions.npz --method margin` then works
too. The command does not see classes defined outside clauq.

## Any other method

Derive from `UncertaintyMethod`, set `name` and `input`, and write three methods:

| Method | Returns |
|---|---|
| `fit(X, y=None)` | `self`, after setting `classes_` |
| `predict_proba(X)` | class probabilities, classes on the last axis |
| `predict_result(X, alpha=0.1)` | an `UncertaintyResult` |

`predict` and `predict_set` come from the base class. Set `gives_sets = False` if the method has no prediction
sets. `input` says what `X` is: `probabilities`, `heads`, `draws`, `credit`, `scene`, `features` or
`patches`. A new kind needs one entry in `INPUTS` (`src/clauq/_base.py`) and one in `example`
(`tests/test_contract.py`).

## Rules

* The constructor only stores its arguments, as in scikit-learn.
* `fit` never sees evaluation labels.
* The same fitted object gives the same result every time. Take a `random_state` for random methods.
* If the method has a coverage guarantee, add a Monte-Carlo test to `tests/test_statistical.py`.
* Describe the method, its assumptions and its primary reference in `docs/methods/`.

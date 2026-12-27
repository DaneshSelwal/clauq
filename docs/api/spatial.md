# clauq.spatial

## Method classes

::: clauq.spatial.SmoothedConformal
    options: {members: false}
::: clauq.spatial.SACP
    options: {members: false}

Both are fitted on a scene and a label map that is zero outside the calibration pixels:

```python
import numpy as np
from clauq.spatial import SACP

model = SACP(window=3, seed=42).fit(p, np.where(calibration, labels, 0))
sets = model.predict_set(p, alpha=0.05)   # boolean (height, width, classes)
```

## Functions

::: clauq.spatial.spatial_split
::: clauq.spatial.spatial_scores
::: clauq.spatial.sacp_scores
::: clauq.spatial.smooth_probabilities
::: clauq.spatial.predict_scene
::: clauq.spatial.evaluate_scene

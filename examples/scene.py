"""Illustrate calibration and evaluation on separate blocks of a simulated scene."""

import numpy as np
from sklearn.linear_model import LogisticRegression

from clauq.scene import evaluate_scene
from clauq.spatial import spatial_split

rng = np.random.default_rng(8)
row, col = np.indices((120, 120))
labels = 1 + (row // 25 + col // 20) % 3
bands = np.eye(3)[labels - 1] + rng.normal(0, 0.55, (*labels.shape, 3))
masks = spatial_split(labels)
train, cal, test = (masks[k] for k in ["train", "calibration", "evaluation"])
model = LogisticRegression().fit(bands[train], labels[train] - 1)
p = model.predict_proba(bands.reshape(-1, 3)).reshape(*labels.shape, 3)
maps, report = evaluate_scene(p, labels, cal, test, window=5)
print(report)
print("Pixels without a unique candidate", maps["uncertain"].sum())

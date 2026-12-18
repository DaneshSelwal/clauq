# Credits and licenses

clauq is released under the Apache License 2.0
([`LICENSE`](https://github.com/DaneshSelwal/clauq/blob/main/LICENSE)).

## Adapted code

| Source | License | Used in |
|---|---|---|
| [Classification Uncertainty Quantification study](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis), stage 00 notebooks (Danesh Selwal) | Apache-2.0 | `clauq.models`: AlexNet, GFNet and ViT-UNet builders, with weight-only restoration and a serializable class-token slice |
| Same study, stages 01 and 02 | Apache-2.0 | `rc3p_sets`, `sacp_scores` and `spatial_split` reproduce the notebook arithmetic |

No third-party code is vendored.

## Dependencies (installed by pip)

| Package | License | Needed for |
|---|---|---|
| NumPy | BSD-3-Clause | core |
| SciPy | BSD-3-Clause | core |
| scikit-learn | BSD-3-Clause | core |
| TensorFlow | Apache-2.0 | `models` extra |
| MkDocs, Material for MkDocs, mkdocstrings | BSD-2-Clause, MIT, ISC | this website |

## Data and checkpoints

The replay uses the [DIAS](https://www.kaggle.com/datasets/daneshselwal/dias-dataset-k01) and
[6-Band](https://www.kaggle.com/datasets/daneshselwal/dias-6-bands-data) scenes and the study's checkpoints on
[Hugging Face](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification). They are
downloaded on demand and not redistributed with clauq.

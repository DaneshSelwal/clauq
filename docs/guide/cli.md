# Command-line tools

Installing clauq adds two commands. Both print JSON and accept `--version`.

## `clauq-run`: saved probabilities

```sh
clauq-run predictions.npz --method all --alpha 0.05
```

The NPZ must contain:

| Array | Shape | Content |
|---|---|---|
| `cal` | (n, K) | calibration probabilities, rows sum to one |
| `y_cal` | (n,) | calibration labels, integers 0 … K−1 |
| `test` | (m, K) | evaluation probabilities, same column order |
| `y_test` | (m,) | evaluation labels |

| Option | Default | Meaning |
|---|---|---|
| `--method` | `lac` | `lac`, `aps`, `raps`, `saps`, `class_conditional`, `clustered`, `rc3p`, `multi_cp`, or `all` |
| `--alpha` | 0.1 | target miscoverage |
| `--param` | none | `NAME=VALUE`, a constructor argument of the method; repeat for more |
| `--bins` | 15 | confidence bins of the calibration error |
| `--output` | none | also write the report to this JSON file |
| `--config` | none | JSON file with these settings; options on the command line win |

`multi_cp` needs `cal` and `test` shaped (heads, n, K). The settings are the fields of
[`RunConfig`](../api/pipeline.md) and are checked before any data is read. As a file:

```json
{"file": "predictions.npz", "method": "raps", "alpha": 0.05, "params": {"penalty": 0.05, "k_reg": 2}}
```

With one method, the output has the classification metrics (accuracy, ECE, Brier, NLL) and the set report
(coverage, mean size, empty and singleton rates, per-class coverage). With `all`, it compares LAC, APS,
RAPS, SAPS, class-conditional LAC and clustered LAC on the same arrays ([`compare`](../api/pipeline.md)).

```python
import numpy as np
np.savez("predictions.npz", cal=p_cal, y_cal=y_cal, test=p_test, y_test=y_test)
```

## `clauq-scene`: a classified scene

```sh
clauq-scene scene.npz results --method sacp --window 5 --alpha 0.05
```

The NPZ must contain `probabilities` (H, W, K), `labels` (H, W; 1 … K, 0 unlabelled) and boolean
`calibration` and `evaluation` masks (H, W). The output directory must not exist.

| Option | Default | Meaning |
|---|---|---|
| `--method` | `aps` | `aps`, `lac`, `raps`, `saps` (tiled, deterministic) or `sacp` (whole scene, randomized, as in the study) |
| `--window` | 3 | odd neighbourhood size |
| `--strength` | 0.5 | weight of the neighbourhood mean; 0 disables smoothing |
| `--seed` | 42 | random draws for `sacp` |
| `--class-conditional` | off | one threshold per class |
| `--tile-rows` | 128 | rows per tile for the tiled methods (memory) |
| `--alpha` | 0.05 | target miscoverage |

It writes `maps.npz` (prediction, sets, set size, uncertain flag) and `report.json`. See
[spatial scenes](scenes.md).

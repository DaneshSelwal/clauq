# clauq.pipeline

`RunConfig` holds the settings of a run and checks them. `run_pipeline` and the
[`clauq-run`](../guide/cli.md) command both use it.

```python
from clauq.pipeline import RunConfig, run_pipeline

report = run_pipeline(RunConfig("predictions.npz", method="raps", alpha=0.05, params={"penalty": 0.05}))
```

::: clauq.pipeline.RunConfig
::: clauq.pipeline.run_pipeline
::: clauq.pipeline.compare

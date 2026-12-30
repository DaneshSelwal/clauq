# clauq.pipeline

`run_pipeline` and the [`clauq-run`](../guide/cli.md) command run what the settings describe.

## From data to Excel

See the [guide](../guide/end-to-end.md).

::: clauq.pipeline.PipelineConfig
    options:
      members: [from_file, jobs]
::: clauq.pipeline.PipelineResult
::: clauq.pipeline.run_pipeline

## On saved probabilities

```python
from clauq.pipeline import RunConfig, run_pipeline

report = run_pipeline(RunConfig("predictions.npz", method="raps", alpha=0.05, params={"penalty": 0.05}))
```

::: clauq.pipeline.RunConfig

## Comparing methods

::: clauq.pipeline.compare
::: clauq.pipeline.Comparison
    options:
      members: [table]

## One saved split

See [One split for every model](../guide/splits.md).

::: clauq.pipeline.split_labels
::: clauq.pipeline.load_split
::: clauq.pipeline.LabelSplit

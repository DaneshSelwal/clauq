# Measuring variation across splits

From a development checkout, run the following command.

```sh
python tools/benchmark_digits.py --seed 0 --repeats 5 --output digits.json
```

Each seed trains a 100-tree random forest on 1,078 handwritten digits. The remaining 719 observations provide 360 calibration and 359 evaluation examples. Six methods share the same probabilities. Clustered calibration reserves half the calibration data for learning groups.

## Reading the results

At a target of 95%, coverage measures how often the true digit appears in the prediction set. A mean size below one implies some empty sets. Inspect the empty rate before treating smaller sets as an improvement. Check the per-digit coverage in the JSON for classes that the overall mean may conceal.

Coverage SD is the sample standard deviation across splits. The same dataset is reused, so this describes split sensitivity. It is not a confidence interval for performance on new scenes.

## Automated runs

Open [benchmark runs](https://github.com/DaneshSelwal/clauq/actions/workflows/benchmark.yml) for the six-method summary and a downloadable JSON artifact with per-split metrics, seeds and library versions. Runs use five consecutive seeds per workflow run number. Rerunning an existing job reuses its seeds.

This benchmark tests a tabular classification workflow. Reproduction of the [remote sensing study](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis) remains separate work.

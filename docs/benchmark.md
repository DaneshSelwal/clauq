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

## Short Kaggle CPU check

The private Kaggle script exercises the installed wheel using Iris, Wine, Digits and a simulated 120 × 120 scene. It runs two small random forests for each tabular dataset, compares six conformal methods, checks classifier and array API agreement for LAC, exercises Multi-CP and checks the ensemble entropy decomposition. The scene check compares complete and tiled prediction maps. The script then runs the package tests.

From a clean checkout with the Kaggle CLI authenticated, replace `YOUR_USERNAME` with your Kaggle account. Use a new temporary job folder for each invocation. A push creates a version of the private `clauq-cpu-smoke` script on that account.

```sh
owner=YOUR_USERNAME
work=$(mktemp -d)
python -m pip wheel --no-deps . -w dist
python tools/kaggle/prepare.py "$owner" "$work/job"
kaggle kernels push -p "$work/job" -t 300
kaggle kernels status "$owner/clauq-cpu-smoke"
```

After the status is complete, download the output.

```sh
kaggle kernels output "$owner/clauq-cpu-smoke" -p "$work/results"
```

The job embeds the wheel and test sources, disables the GPU and internet, and uses the Python scientific packages and pytest already installed on Kaggle. Keep exactly one clauq wheel in `dist/`. The five-minute timeout applies to the job. Queue and startup times vary.

Check `verified.txt` for the Git revision, wheel SHA-256 and elapsed script time, `tests.xml` for test outcomes and `smoke.json` for metrics and package versions. A pass confirms that the interfaces work in this runtime. Small held-out samples and synthetic scenes cannot establish coverage on real satellite images.

### CPU run on 18 December 2026

The wheel built from [af08585](https://github.com/DaneshSelwal/clauq/commit/af08585d711aa343e4599cb1c9e7866bb86a204e) passed 26 tests on Python 3.13.18 with NumPy 2.1.3, SciPy 1.16.3 and scikit-learn 1.6.1. The script took 17.83 seconds including installation and tests. These results use one split per dataset.

| Data | Evaluation examples | Accuracy | Prediction sets | Target | Observed coverage |
| --- | ---: | ---: | --- | ---: | ---: |
| Iris | 30 | 93.33% | LAC | 90% | 100% |
| Wine | 36 | 100% | LAC | 90% | 88.89% |
| Digits | 360 | 95.56% | LAC | 90% | 90.56% |
| Simulated scene | 1,800 | 80.89% | Spatial APS | 95% | 96.28% |

Wine illustrates why accuracy and set coverage differ. The classifier ranked the correct class first for all 36 examples, but the calibrated threshold excluded it on four. On the simulated scene, processing 13 rows at a time yielded identical maps to processing the full scene.

# Metrics

## Prediction sets (`set_report`)

| Key | Definition |
|---|---|
| `coverage` | fraction of examples whose true label is in the set |
| `target` | \(1-\alpha\) |
| `mean_size` | average number of labels per set |
| `empty_rate` | fraction of empty sets |
| `singleton_rate` | fraction of sets with exactly one label |
| `class_coverage` | coverage among examples of each class (`None` if absent) |

A mean size below one implies empty sets; inspect `empty_rate` before reading small sets as better.
The Monte-Carlo standard error of coverage on \(m\) test points is about \(\sqrt{\alpha(1-\alpha)/m}\).

## Probabilities (`classification_report`)

| Key | Definition |
|---|---|
| `accuracy` | fraction with \(\arg\max_k \hat p_k = y\) |
| `ece` | top-label expected calibration error with \(B\) equal-width bins (default 15): \(\sum_b \big|\sum_{i\in b} (\mathbb 1[\hat y_i = y_i] - \max_k \hat p_{ik})\big| / m\) (Naeini et al., 2015; Guo et al., 2017) |
| `brier` | multiclass Brier score \(\frac1m\sum_i \sum_k (\hat p_{ik} - \mathbb 1[y_i=k])^2\) (Brier, 1950) |
| `nll` | negative log-likelihood \(-\frac1m\sum_i \log \hat p_{i y_i}\), probabilities clipped at \(10^{-15}\) |

Brier score and log loss are proper scoring rules (Gneiting and Raftery, 2007): they reward honest
probabilities. ECE depends on the binning and is not proper; report it alongside them.

# Scores: LAC, APS, RAPS, SAPS

Notation: \(\hat p_{(1)} \ge \hat p_{(2)} \ge \dots\) are the sorted probabilities of an example,
\(o(x,y)\) is the rank of label \(y\) (1 for the top class) and \(U\) is 1 for deterministic scores or a
uniform draw for randomized ones. All are computed by `clauq.conformal.scores(p, method)`.

## LAC (least ambiguous set-valued classifier)

\[ s(x,y) = 1 - \hat p_y(x). \]

Sadinle, Lei and Wasserman (2019) show that, if \(\hat p\) were the true conditional probability, this gives
the smallest expected set size among sets with marginal coverage \(1-\alpha\). Sets can be empty when no
label reaches \(1-\hat q\). Coverage concentrates on easy examples; hard ones are covered less often.

## APS (adaptive prediction sets)

\[ s(x,y) = \sum_{j < o(x,y)} \hat p_{(j)}(x) \;+\; U\, \hat p_y(x). \]

The score is the probability mass that must be included, in rank order, before reaching \(y\)
(Romano, Sesia and Candès, 2020). Sets grow on uncertain examples, which brings coverage across easy and
hard examples closer together. An empty set occurs only when the top probability itself exceeds \(\hat q\).

## RAPS (regularized APS)

\[ s(x,y) = s_\text{APS}(x,y) + \lambda\, \big(o(x,y) - k_\text{reg}\big)^+ . \]

The penalty discourages adding low-ranked labels from a long tail of small probabilities
(Angelopoulos et al., 2021). Defaults: \(\lambda = 0.01\), \(k_\text{reg} = 1\). The paper tunes both on held-out
data; clauq does not tune them. Choose them on validation data, not on the calibration or test set.

## SAPS (sorted adaptive prediction sets)

\[
s(x,y) = \begin{cases} U\, \hat p_{(1)}(x) & o(x,y) = 1,\\
\hat p_{(1)}(x) + \lambda\,\big(o(x,y) - 2 + U\big) & o(x,y) \ge 2. \end{cases}
\]

SAPS keeps only the top probability and replaces the others by their rank (Huang et al., 2024), because the
tail probabilities of deep networks are often poorly calibrated. Default \(\lambda = 0.1\) (`weight`).

## Example

```python
from clauq.conformal import conformal_sets
from clauq.metrics import set_report

for method in ("lac", "aps", "raps", "saps"):
    sets = conformal_sets(p_cal, y_cal, p_test, alpha=0.1, method=method, random_state=1)
    print(method, set_report(y_test, sets, alpha=0.1)["mean_size"])
```

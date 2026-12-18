# Class-wise coverage

Marginal coverage can hide a class that is almost never covered: in the 6-Band replay one class was covered
for 23 of 68 pixels under a 95 % target ([study](../study.md)).

## Class-conditional (Mondrian) calibration

Compute one threshold per class from the calibration examples of that class:

\[ \hat q_k = \text{quantile of } \{S_i : Y_i = k\} \text{ at rank } \lceil (n_k+1)(1-\alpha)\rceil,
\qquad C(x) = \{y : s(x,y) \le \hat q_y\}. \]

If examples are exchangeable within each class, \(P(Y \in C(X) \mid Y = k) \ge 1-\alpha\) for every \(k\)
(Vovk et al., 2003; Sadinle et al., 2019). A class needs \(n_k \ge \lceil 1/\alpha\rceil - 1\) calibration
examples; with fewer, \(\hat q_k = \infty\) and the class is in every set.

```python
import numpy as np
from clauq.conformal import conformal_sets

sets = conformal_sets(p_cal, y_cal, p_test, alpha=0.05, groups=np.arange(p_cal.shape[1]))
```

`groups` accepts any integer label per class; classes sharing a group share a threshold. In scenes, use
`evaluate_scene(..., class_conditional=True)` or `clauq-scene --class-conditional`.

## Clustered calibration

With many classes and few examples each, Ding et al. (2023) pool classes with similar score distributions.
`clauq.benchmark.clustered_sets` splits the calibration data in two halves. On the first it represents
each class by its mean probability vector and groups classes with k-means; on the second it fits one
threshold per group. Because the clusters come from separate data, coverage is at least \(1-\alpha\) within
each cluster, but not for each class.

!!! note "Adaptation"
    Ding et al. embed classes by quantiles of their scores and keep a separate cluster for rare classes.
    clauq uses mean probability profiles and no rare-class cluster.

## RC3P (rank-calibrated class-conditional CP)

Shi et al. (2024) add a per-class **rank limit** \(\hat k_y\): label \(y\) enters the set only if it is among
the top \(\hat k_y\) labels **and** passes its class threshold,

\[ C(x) = \{\, y : \hat p_y(x) \ge \hat t_y \text{ and } o(x,y) \le \hat k_y \,\}. \]

`clauq.conformal.rc3p_sets` follows the classification study notebook:

1. For each class \(c\) and rank \(r\), the error \(e_c(r)\) is the fraction of class-\(c\) calibration
   examples ranked below \(r\).
2. The working level is \(\alpha' = \alpha - g/\sqrt{n/K}\) (`truncated_gap` \(g\), default 0.1).
3. A grid of rank limits between the smallest admissible rank and \(K\) is searched; for each candidate,
   \(\hat t_c\) is the class-\(c\) quantile at level \(\alpha' - e_c(\hat k_c)\) among calibration examples
   within the limit.
4. The candidate with the smallest total calibration set size is kept.

!!! warning "Coverage is empirical here"
    The rank limits and thresholds are chosen on the same calibration data, as in the study notebook, so
    the class-wise guarantee of the paper does not carry over. Check per-class coverage on held-out data.

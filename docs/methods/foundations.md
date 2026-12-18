# Conformal foundations

## Setting

A fitted classifier maps an input \(x\) to probabilities \(\hat p(x) = (\hat p_1(x),\dots,\hat p_K(x))\).
A **score** \(s(x, y)\) measures how unusual label \(y\) is for \(x\); large means implausible. Split
conformal prediction holds out \(n\) calibration examples \((X_i, Y_i)\) that were not used to fit the
model, computes their scores \(S_i = s(X_i, Y_i)\), and sets

\[
\hat q = S_{(k)}, \qquad k = \lceil (n+1)(1-\alpha) \rceil ,
\]

the \(k\)-th smallest calibration score, with \(\hat q = +\infty\) when \(k > n\). The prediction set is

\[
C(x) = \{\, y : s(x, y) \le \hat q \,\}.
\]

`clauq.conformal.quantile` computes \(\hat q\); `prediction_sets` applies it.

## Guarantee

If the calibration examples and the test example are exchangeable (for example i.i.d.), then

\[
1-\alpha \;\le\; P\big(Y_{n+1} \in C(X_{n+1})\big) \;\le\; 1-\alpha+\frac{1}{n+1},
\]

where the upper bound needs scores without ties (Vovk et al., 2005; Lei et al., 2018). The probability
is over the calibration set **and** the test point. The model can be arbitrarily wrong; a poor model gives
large sets, not lower coverage.

## What it does not promise

* **Coverage of one realised test set.** Given the calibration set, coverage on new data is a random
  variable with distribution \(\text{Beta}(k,\, n+1-k)\) (no ties). With \(n=500\), \(\alpha=0.05\) its
  standard deviation is about 0.01.
* **Conditional coverage.** Coverage for a given \(x\), class or region can be far from \(1-\alpha\).
  Class-wise guarantees need [class-wise calibration](conditional.md).
* **Dependent data.** Spatially autocorrelated pixels split by blocks are not exchangeable
  ([spatial scores](spatial.md)).

## Sample size

\(\hat q\) is finite only when \(\lceil (n+1)(1-\alpha)\rceil \le n\), that is \(n \ge \lceil 1/\alpha \rceil - 1\):
9 calibration examples for \(\alpha=0.1\), 19 for \(\alpha=0.05\). With fewer, every label is in every set.
The same bound applies to each class or group under class-wise calibration.

## Ties and randomization

Deterministic APS, RAPS and SAPS scores can tie, which makes sets larger than necessary (the lower bound
still holds). Passing `random_state` to `conformal_sets` draws \(U \sim \text{Uniform}(0,1)\) per example
and breaks ties, recovering the upper bound. Use a seed independent of the data split.

## How clauq checks this

`tests/test_statistical.py` draws calibration and test sets thousands of times and checks that average
coverage lies between the bounds within four Monte-Carlo standard errors, for each score, randomized and
deterministic, class-conditional, clustered, Multi-CP and the scikit-learn wrapper. A small-sample case
(\(n=20\)) fails if the \(+1\) in \((n+1)(1-\alpha)\) is dropped.

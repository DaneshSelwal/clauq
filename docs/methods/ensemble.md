# Ensembles and credal sets

`clauq.ensemble.ensemble_report(draws)` summarises \(M\) probability vectors per example: ensemble members,
Monte-Carlo dropout passes or posterior draws, shaped (members, samples, classes).

## Entropy decomposition

With \(\bar p = \frac{1}{M}\sum_m p^{(m)}\) and entropy normalised to \([0, 1]\),
\(H(p) = -\sum_k p_k \log p_k / \log K\):

\[
\underbrace{H(\bar p)}_{\text{total}} \;=\;
\underbrace{\tfrac{1}{M}\textstyle\sum_m H\big(p^{(m)}\big)}_{\text{aleatoric}} \;+\;
\underbrace{H(\bar p) - \tfrac{1}{M}\textstyle\sum_m H\big(p^{(m)}\big)}_{\text{epistemic}}.
\]

The epistemic part is the mutual information between the label and the member; it is non-negative by
Jensen's inequality (Depeweg et al., 2018). High aleatoric uncertainty means every member is unsure; high
epistemic uncertainty means members disagree (Lakshminarayanan et al., 2017).

## Bounds and credal sets

`lower` and `upper` are the per-class minimum and maximum over members. `credal_sets` keeps every label whose
upper probability reaches the largest lower probability, the interval-dominance rule (Troffaes, 2007):
labels dominated by another label for every member are removed.

## Flip rate

The fraction of members whose top class differs from the top class of \(\bar p\).

!!! note
    These are descriptive summaries. They carry no coverage guarantee; for one, calibrate \(\bar p\) with a
    [conformal score](scores.md).

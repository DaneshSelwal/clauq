# CREDIT and CreDE

Both summarise disagreement inside a deep ensemble as probability intervals (credal sets). They are the
study's stages 04 and 05.

## CreDE: credal deep ensembles

For \(M\) members, [`ensemble_report`](ensemble.md) returns the mean \(\bar p\). It also returns per-class
bounds \(\underline p_k = \min_m p^{(m)}_k\) and \(\overline p_k = \max_m p^{(m)}_k\), and the decomposition

\[
\mathrm{TU} = H(\bar p), \qquad \mathrm{AU} = \tfrac1M \textstyle\sum_m H\big(p^{(m)}\big), \qquad
\mathrm{EU} = \mathrm{TU} - \mathrm{AU},
\]

with entropies divided by \(\log K\). The credal set keeps label \(k\) when
\(\overline p_k \ge \max_j \underline p_j\) (interval dominance).

## CREDIT: distilled credal intervals

Running \(M\) members at test time is expensive. CREDIT trains a single *student* with four heads on the
ensemble's outputs:

| Head | Target | Loss (weight) |
|---|---|---|
| `p_star` | \(\bar p\) | KL divergence (1) |
| `p_low` | \(\underline p\) | squared error (0.5) |
| `delta_p` | \(\overline p - \underline p\) | squared error (0.5) |
| `au` | AU of the ensemble | squared error (0.5) |

`clauq.ensemble.credit_targets(draws)` computes the targets, and `clauq.models.training.train_credit` trains the
student. `credit_uncertainty(...)` turns the outputs into TU (the entropy of `p_star`), AU (capped at TU) and
EU = TU − AU. It also gives bounds \([\underline p, \min(1, \underline p + \Delta p)]\) and their
interval-dominance sets. The learned bounds need not form a valid credal set, so those sets use
`credal_sets(..., check=False)`.

### Bounds that agree with the prediction

The table above is the study's student, `bounds="separate"`. Nothing ties its `p_low` to `p_star`. If the output of a
rare class is near 0, squared error hardly corrects it: the gradient contains the factor
\(\underline p(1-\underline p)\). One AlexNet student on DIAS predicted class 7 with a probability of 0.98 and gave
it a lower bound of 0.00003, so class 7 was never in a set.

With `bounds="around_mean"` the student learns two shares \(a_k, b_k \in (0, 1)\) instead and builds the bounds around
`p_star`:

\[
\underline p_k = a_k\, p^\star_k, \qquad \overline p_k = p^\star_k + b_k\,(1 - p^\star_k).
\]

Both are trained with cross-entropy (weight 0.5 each), which also corrects an output that is near 0. They always form
a valid credal set, and the predicted class is always in it, up to rounding. The gradient of the bounds stops at
`p_star`. `credit_predict` returns the same four outputs for both kinds.

Measured on 6,737 test pixels of DIAS (65 bands). Everything was decided on validation pixels, and the test pixels were
evaluated once. AlexNet is the mean of three seeds, GFNet and ViT are one seed each.

| Student | Accuracy | Coverage of the sets | Class 7 in its set | Mean set size |
|---|---|---|---|---|
| AlexNet, `separate` | 0.9987 | 0.9691 | 0.000 | 1.004 |
| AlexNet, `around_mean` | 0.9989 | 0.9989 | 0.988 | 1.000 |
| GFNet, `separate` | 0.9997 | 0.9997 | 1.000 | 1.000 |
| GFNet, `around_mean` | 0.9997 | 0.9997 | 1.000 | 1.000 |
| ViT, `separate` | 0.9999 | 0.9999 | 1.000 | 1.000 |
| ViT, `around_mean` | 0.9990 | 0.9990 | 0.995 | 1.000 |

The AlexNet fault appeared with all three seeds and is gone with all three. ViT made 7 errors instead of 1; one seed
cannot tell whether that is chance. This is one scene, and almost every set holds one class, so the coverage here is
the accuracy of the student.

| | Default |
|---|---|
| `train_credit`, `credit_student` | `separate`: the study's recipe, and its saved weights load |
| `clauq-run settings.yaml`, `PipelineConfig` | `credit_bounds: around_mean` |

```python
from clauq.ensemble import credit_targets, credit_uncertainty
from clauq.models.training import member_probabilities, train_credit, train_ensemble, credit_predict

members = train_ensemble("GFNet", x_train, y_train, (x_val, y_val), num_classes=8)
draws = member_probabilities(members, x_train)
student = train_credit("GFNet", x_train, credit_targets(draws),
                       (x_val, credit_targets(member_probabilities(members, x_val))), 8,
                       bounds="around_mean")
u = credit_uncertainty(**credit_predict(student, x_test))
```

!!! note
    Credal sets carry no coverage guarantee. On DIAS their coverage was 77–99%, depending on the model.
    For a guarantee, calibrate \(\bar p\) or `p_star` with a [conformal score](scores.md).

# Multi-head sets (Multi-CP)

A model with \(H\) heads, or \(H\) separate models, gives \(H\) probability matrices. `multi_cp` calibrates each
head at level \(\alpha/H\) and keeps only labels accepted by every head:

\[ C(x) = \bigcap_{h=1}^{H} C_h(x), \qquad C_h \text{ calibrated at } \alpha/H. \]

By the union bound,

\[ P\big(Y \notin C(X)\big) \le \sum_{h=1}^{H} P\big(Y \notin C_h(X)\big) \le H \cdot \frac{\alpha}{H} = \alpha, \]

so coverage is at least \(1-\alpha\) whenever each head satisfies the split conformal assumptions. The bound
is conservative: coverage is usually above target, and each \(C_h\) is larger than at level \(\alpha\). The
intersection pays off when the heads make different errors.

```python
from clauq.conformal import multi_cp

sets = multi_cp(p_cal_heads, y_cal, p_test_heads, alpha=0.05, method="aps")
# p_*_heads: arrays of shape (heads, samples, classes)
```

Extra keyword arguments go to `conformal_sets` for every head.

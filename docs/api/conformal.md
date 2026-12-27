# clauq.conformal

## Method classes

Each follows the [common rule](base.md): `fit(p_cal, y_cal)`, then `predict`, `predict_set` or `predict_result`.

::: clauq.conformal.LAC
    options: {members: false}
::: clauq.conformal.APS
    options: {members: false}
::: clauq.conformal.RAPS
    options: {members: false}
::: clauq.conformal.SAPS
    options: {members: false}
::: clauq.conformal.ClassConditional
    options: {members: false}
::: clauq.conformal.Clustered
    options: {members: [fit]}
::: clauq.conformal.RC3P
    options: {members: false}
::: clauq.conformal.MultiCP
    options: {members: false}

## Around a scikit-learn classifier

::: clauq.conformal.SplitConformalClassifier
    options:
      members: [fit, predict, predict_proba, predict_result, predict_set]
      inherited_members: [predict_set]
      show_if_no_docstring: true

## Functions

::: clauq.conformal.conformal_sets
::: clauq.conformal.scores
::: clauq.conformal.prediction_sets
::: clauq.conformal.quantile
::: clauq.conformal.clustered_sets
::: clauq.conformal.multi_cp
::: clauq.conformal.rc3p_sets

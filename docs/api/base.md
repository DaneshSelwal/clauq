# The common rule

Every uncertainty method is a class with the same calls. [Adding a method](../guide/new-method.md) shows how to
write one.

::: clauq.UncertaintyMethod
    options:
      members: [fit, predict, predict_proba, predict_result, predict_set]

::: clauq.UncertaintyResult

::: clauq.CalibratedMethod
    options:
      members: [fit, compute_sets]

::: clauq.available_methods
::: clauq.get_method

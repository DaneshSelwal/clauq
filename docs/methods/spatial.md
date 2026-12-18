# Spatial scores and SACP

Neighbouring pixels of a land-cover scene usually share a class. Spatial scores use this: a label that is
implausible for the neighbours is made less plausible for the centre pixel.

## Smoothed scores (`spatial_scores`)

For a base score \(s\) (APS by default) and a \(w \times w\) window \(N(i)\) around pixel \(i\),

\[ \tilde s(i, y) = (1-\beta)\, s(i, y) + \beta\, \frac{1}{|N(i)|} \sum_{j \in N(i)} s(j, y), \]

where \(N(i)\) excludes the centre and pixels outside the image, and \(\beta\) is `strength` (default 0.5).
The scene command computes it in tiles with a halo, so the result does not depend on `tile_rows`.

## SACP (`sacp_scores`)

Spatial-aware conformal prediction (Liu et al., 2024) as run in stage 02 of the classification study:

* randomized APS with one uniform draw per pixel, in row-major order, from seed 42;
* the window mean with replicated edge pixels (`mode="nearest"`), excluding the centre;
* the whole scene at once, never tiles.

Select it with `method="sacp"` in `evaluate_scene` or `clauq-scene --method sacp`. With these rules clauq
reproduced every published SACP coverage, set size, singleton and empty rate of DIAS and 6-Band.

## When does the guarantee hold?

The smoothed score depends on neighbouring **probabilities** but on no label, so it is computed the same
way for calibration and evaluation pixels. If those pixels were assigned at random from the same scene,
the split conformal guarantee would apply. In practice the splits are by spatial blocks, to keep training
patches away from held-out pixels, and nearby pixels are correlated. Calibration and evaluation pixels are
then not exchangeable, and coverage is empirical: in the replay 30 of 42 overall scores reached 95 %.

## Choosing the window

Larger windows smooth more, usually giving smaller sets but more errors at class boundaries. Choose the
window and strength on validation pixels, then calibrate and evaluate once. Class-conditional thresholds
(`class_conditional=True`) protect small classes that smoothing tends to absorb.

# Domain-adaptive probabilistic model (DAPM)

`clauq.models.dapm.DAPM` puts a probabilistic head on a frozen patch classifier. It is the study's stages 08 to 10.
The backbone's penultimate activations \(f(x)\) are the input. Labelled pixels form the *source* domain and
unlabelled pixels of the same scene the *target* domain.

## Stage 1: latent space with domain alignment

A Gaussian encoder gives \(q(z\mid x) = \mathcal N\big(\mu(f), \operatorname{diag}\sigma^2(f)\big)\) with a
64-dimensional \(z\). Five networks are trained jointly with Adam (learning rate \(10^{-3}\), 20 epochs, batch 128):

\[
\mathcal L_1 = \lVert f_s - \hat f_s \rVert^2 + \lVert f_t - \hat f_t \rVert^2
+ 0.01\,\big[\mathrm{KL}_s + \mathrm{KL}_t\big]
+ \mathrm{CE}\big(y_s, g(z_s)\big)
+ 0.2\,\big[\mathrm{BCE}(0, d(z_s)) + \mathrm{BCE}(1, d(z_t))\big].
\]

\(\hat f_s, \hat f_t\) come from separate source and target decoders. \(g\) is the classifier, and \(d\) is a
domain discriminator behind a gradient-reversal layer (Ganin and Lempitsky, 2015). Reversal pushes the encoder
towards features the discriminator cannot separate. Each KL term is the divergence of \(q(z\mid x)\) from
\(\mathcal N(0, I)\).

The encoder's log-variance has an upper limit, `max_logvar=10`. Without it, a backbone with large activations gives
the untrained encoder log-variances of 30 to 125 (seen with AlexNet on DIAS); their exponential dominates the loss or
overflows, and whether the training survives depends on the seed. The study had no limit: `max_logvar=None` gives its
network, and models saved without this setting are loaded without the limit. If the loss is no longer finite, `fit`
raises `FloatingPointError`.

## Stage 2: label diffusion

A conditional denoiser \(\epsilon_\theta(z, y_t, g(\mu), t)\) is trained on one-hot labels \(y_0\). The
forward process is \(y_t = \sqrt{\bar\alpha_t}\,y_0 + \sqrt{1-\bar\alpha_t}\,\epsilon\), with \(T = 100\) linear
betas from \(10^{-4}\) to \(0.02\) (Ho et al., 2020). Target pixels use the classifier's soft output as \(y_0\)
at weight 0.5. Stage 1 networks stay frozen.

## Prediction and uncertainty

* `predict_proba(x)` returns \(g(\mu(f(x)))\). It is deterministic, and the study's stage 10 feeds it to
  conformal prediction: split, class-conditional, RC3P, RAPS, and clustered CP on the latent means
  (`transform`).
* `sample(x, n)` draws \(z \sim q(z\mid x)\), runs the reverse chain from Gaussian noise with guidance
  \(g(\mu)\), and applies a softmax. This gives \(n\) probability vectors per pixel.
* `clauq.ensemble.flip_rate(draws, 0.05)` takes the argmax of the mean draw as the prediction. It marks a pixel
  uncertain when more than 5% of draws pick another class (stage 09).

```python
from clauq.models.dapm import DAPM
from clauq.ensemble import flip_rate

dapm = DAPM(backbone, num_classes=8).fit(x_train, y_train, x_unlabelled,
                                         validation=(x_val, y_val))
p = dapm.predict_proba(x_test)          # conformal input
f = flip_rate(dapm.sample(x_test, 30))  # sampling uncertainty
dapm.save("dapm", "GFNet")              # study file names; DAPM.load(backbone, "dapm", "GFNet")
```

!!! note "What is and is not guaranteed"
    The flip rate is descriptive. Coverage guarantees come only from the conformal step on
    `predict_proba`, under the usual exchangeability assumption. Training uses random batches, so a
    retrained DAPM matches the study only up to run-to-run variation. The study's own weights load
    exactly with `DAPM.load`.

"""Domain-adaptive probabilistic model (DAPM) on a frozen patch classifier.

Adapted from the stage 08-10 notebooks of Danesh Selwal's Apache-2.0
Classification_Uncertainty_Quantification_Analysis study. A VAE encoder maps the
backbone's penultimate features to a latent code. A classifier, two decoders and a
gradient-reversal domain discriminator are trained on labelled (source) and
unlabelled (target) pixels of the same scene (stage 1). A conditional diffusion
model over one-hot labels is then trained on the frozen encoder (stage 2).

``predict_proba`` gives the deterministic classifier output on the latent mean,
which the study feeds to conformal prediction (stage 10). ``sample`` draws class
probabilities through the reverse diffusion chain (stage 9); summarise the draws
with :func:`clauq.ensemble.flip_rate`. Layer and file names match the study, so its
saved weights load directly. Requires TensorFlow (``pip install "clauq[models]"``).
"""

import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from .._base import UncertaintyMethod, UncertaintyResult, check_alpha
from ..ensemble import flip_rate

PARTS = (
    "encoder",
    "source_decoder",
    "target_decoder",
    "classifier",
    "discriminator",
    "diffusion",
)

DEFAULTS = {
    "latent_dim": 64,
    "decoder_hidden_dim": 256,
    "discriminator_hidden_dim": 128,
    "classifier_hidden_dim": 128,
    "diffusion_hidden_dim": 256,
    "t_embed_dim": 32,
    "diffusion_T": 100,
    "beta_start": 1e-4,
    "beta_end": 2e-2,
}
# Upper limit of the encoder's log-variance. The study had none.
MAX_LOGVAR = 10.0

# Study loss weights and optimiser settings (stage 08).
WEIGHTS = {"src_recon": 1.0, "tgt_recon": 1.0, "kl": 0.01, "ce": 1.0, "domain": 0.2}
TARGET_DIFFUSION_WEIGHT = 0.5


@tf.keras.utils.register_keras_serializable(package="clauq")
class Sampling(layers.Layer):
    """Reparameterisation: z = mu + exp(logvar / 2) * eps."""

    def call(self, inputs):
        z_mu, z_logvar = inputs
        eps = tf.random.normal(shape=tf.shape(z_mu))
        return z_mu + tf.exp(0.5 * z_logvar) * eps


@tf.keras.utils.register_keras_serializable(package="clauq")
class GradientReversal(layers.Layer):
    """Identity forward; multiplies the gradient by -lambda_ backward."""

    def __init__(self, lambda_=1.0, **kwargs):
        super().__init__(**kwargs)
        self.lambda_ = float(lambda_)

    def call(self, x):
        lambda_ = self.lambda_

        @tf.custom_gradient
        def flip(v):
            return v, lambda dy: -lambda_ * dy

        return flip(x)

    def get_config(self):
        return {**super().get_config(), "lambda_": self.lambda_}


def build_encoder(feature_dim, latent_dim=64, hidden_dim=256, max_logvar=None):
    inp = keras.Input(shape=(feature_dim,), name="enc_feature_in")
    h = layers.Dense(hidden_dim, activation="relu", name="enc_h1")(inp)
    h = layers.Dense(hidden_dim, activation="relu", name="enc_h2")(h)
    z_mu = layers.Dense(latent_dim, name="z_mu")(h)
    z_logvar = layers.Dense(latent_dim, name="z_logvar")(h)
    if max_logvar is not None:
        # Large features give an untrained encoder a log-variance whose exponential
        # overflows, and the training never recovers.
        z_logvar = keras.ops.minimum(z_logvar, float(max_logvar))
    z = Sampling(name="z_sample")([z_mu, z_logvar])
    return keras.Model(inp, [z_mu, z_logvar, z], name="dapm_full_encoder")


def build_decoder(latent_dim, feature_dim, hidden_dim=256, name="dapm_full_decoder"):
    inp = keras.Input(shape=(latent_dim,), name=f"{name}_z_in")
    h = layers.Dense(hidden_dim, activation="relu", name=f"{name}_h1")(inp)
    h = layers.Dense(hidden_dim, activation="relu", name=f"{name}_h2")(h)
    out = layers.Dense(feature_dim, activation="linear", name=f"{name}_out")(h)
    return keras.Model(inp, out, name=name)


def build_classifier(latent_dim, num_classes, hidden_dim=128):
    inp = keras.Input(shape=(latent_dim,), name="clf_z_in")
    h = layers.Dense(hidden_dim, activation="relu", name="clf_h1")(inp)
    out = layers.Dense(num_classes, activation="softmax", name="clf_out")(h)
    return keras.Model(inp, out, name="dapm_full_classifier")


def build_discriminator(latent_dim, hidden_dim=128, grl_lambda=1.0):
    inp = keras.Input(shape=(latent_dim,), name="disc_z_in")
    x = GradientReversal(lambda_=grl_lambda, name="disc_grl")(inp)
    x = layers.Dense(hidden_dim, activation="relu", name="disc_h1")(x)
    x = layers.Dense(hidden_dim, activation="relu", name="disc_h2")(x)
    out = layers.Dense(1, activation="sigmoid", name="disc_out")(x)
    return keras.Model(inp, out, name="dapm_full_discriminator")


def build_diffusion(latent_dim, num_classes, T=100, t_embed_dim=32, hidden_dim=256):
    z_in = keras.Input(shape=(latent_dim,), name="diff_z_in")
    y_t = keras.Input(shape=(num_classes,), name="diff_y_t")
    guide = keras.Input(shape=(num_classes,), name="diff_guidance")
    t_in = keras.Input(shape=(1,), dtype="int32", name="diff_t")
    t_emb = layers.Embedding(T + 1, t_embed_dim, name="diff_t_embed")(t_in)
    t_emb = layers.Flatten(name="diff_t_flat")(t_emb)
    x = layers.Concatenate(name="diff_concat")([z_in, y_t, guide, t_emb])
    x = layers.Dense(hidden_dim, activation="relu", name="diff_h1")(x)
    x = layers.Dense(hidden_dim, activation="relu", name="diff_h2")(x)
    eps = layers.Dense(num_classes, activation="linear", name="diff_eps_pred")(x)
    return keras.Model([z_in, y_t, guide, t_in], eps, name="dapm_full_diffusion")


def beta_schedule(T, beta_start=1e-4, beta_end=2e-2):
    """Linear betas with their alphas and cumulative products."""
    betas = np.linspace(beta_start, beta_end, T, dtype=np.float32)
    alphas = 1.0 - betas
    return betas, alphas, np.cumprod(alphas)


def feature_extractor(backbone):
    """Frozen sub-model returning the backbone's penultimate activations."""
    model = keras.Model(backbone.input, backbone.layers[-2].output)
    model.trainable = False
    return model


def _kl(z_mu, z_logvar):
    return -0.5 * tf.reduce_mean(
        tf.reduce_sum(1.0 + z_logvar - tf.square(z_mu) - tf.exp(z_logvar), axis=-1)
    )


def _sse(a, b):
    return tf.reduce_mean(tf.reduce_sum(tf.square(a - b), axis=-1))


def _bce(y_true, y_prob):
    return tf.reduce_mean(keras.losses.binary_crossentropy(y_true, y_prob))


def _finite_mean(losses, stage, epoch):
    mean = float(np.mean(losses))
    if not np.isfinite(mean):
        raise FloatingPointError(
            f"DAPM stage {stage}: the loss is not finite in epoch {epoch + 1}. "
            "Use a lower learning_rate or max_logvar"
        )
    return mean


class DAPM(UncertaintyMethod):
    """DAPM head on a frozen Keras backbone whose last layer is the softmax.

    Besides X and y, :meth:`fit` needs unlabelled target patches. The method gives no
    prediction sets; pass :meth:`predict_proba` to a conformal method for those.
    """

    name = "dapm"
    input = "patches"
    gives_sets = False

    def __init__(self, backbone, num_classes, *, max_logvar=MAX_LOGVAR, **config):
        unknown = set(config) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown DAPM settings: {sorted(unknown)}")
        if not isinstance(num_classes, int) or num_classes < 2:
            raise ValueError("num_classes must be an integer of at least 2")
        self.backbone = backbone
        self.max_logvar = max_logvar
        self.config = {**DEFAULTS, **config, "max_logvar": max_logvar}
        self.num_classes = num_classes
        self.classes_ = np.arange(num_classes)
        self.features = feature_extractor(backbone)
        self.feature_dim = int(self.features.output.shape[-1])
        c = self.config
        latent = c["latent_dim"]
        self.encoder = build_encoder(
            self.feature_dim, latent, c["decoder_hidden_dim"], max_logvar
        )
        self.source_decoder = build_decoder(
            latent,
            self.feature_dim,
            c["decoder_hidden_dim"],
            name="dapm_full_source_decoder",
        )
        self.target_decoder = build_decoder(
            latent,
            self.feature_dim,
            c["decoder_hidden_dim"],
            name="dapm_full_target_decoder",
        )
        self.classifier = build_classifier(
            latent, num_classes, c["classifier_hidden_dim"]
        )
        self.discriminator = build_discriminator(latent, c["discriminator_hidden_dim"])
        self.diffusion = build_diffusion(
            latent,
            num_classes,
            c["diffusion_T"],
            c["t_embed_dim"],
            c["diffusion_hidden_dim"],
        )
        self.betas, self.alphas, self.alpha_bars = beta_schedule(
            c["diffusion_T"], c["beta_start"], c["beta_end"]
        )
        self._feat = tf.function(
            lambda x: self.features(x, training=False), reduce_retracing=True
        )
        self._head = tf.function(self._head_fn, reduce_retracing=True)
        self._reverse = None
        self.history_ = None

    # ── inference ────────────────────────────────────────────────────────────
    def _head_fn(self, f):
        z_mu, z_logvar, _ = self.encoder(f, training=False)
        return z_mu, z_logvar, self.classifier(z_mu, training=False)

    def _batches(self, x, batch_size):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 4:
            raise ValueError("Expected patches shaped (n, height, width, bands)")
        for i in range(0, len(x), batch_size):
            yield self._feat(x[i : i + batch_size])

    def transform(self, x, batch_size=256):
        """Latent means z_mu, the study's embedding for clustered conformal."""
        out = [self._head(f)[0].numpy() for f in self._batches(x, batch_size)]
        return np.nan_to_num(np.concatenate(out))

    def predict_proba(self, x, batch_size=256):
        """Classifier probabilities on z_mu, row-normalised as in stage 10."""
        out = [self._head(f)[2].numpy() for f in self._batches(x, batch_size)]
        p = np.clip(np.nan_to_num(np.concatenate(out).astype(np.float64)), 0, 1)
        s = p.sum(1, keepdims=True)
        return p / np.where(s <= 1e-12, 1.0, s)

    def __call__(self, x):
        return self.predict_proba(x)

    def predict_result(self, x, alpha=0.1, *, n_samples=30, threshold=0.05, seed=42):
        """Return the classifier output with the flip rate over diffusion draws.

        ``prediction`` and ``probabilities`` come from :meth:`predict_proba`. The flip
        rate, uncertain flag and gap summarise ``n_samples`` draws around the top label
        of their own mean, as in the study's stage 09. alpha has no effect.
        """
        alpha = check_alpha(alpha)
        p = self.predict_proba(x)
        r = flip_rate(self.sample(x, n_samples, seed=seed), threshold)
        return UncertaintyResult(
            method=self.name,
            alpha=alpha,
            prediction=self.classes_[p.argmax(-1)],
            probabilities=p,
            uncertainty={k: r[k] for k in ("flip_rate", "uncertain", "gap")},
        )

    def _reverse_chain(self):
        if self._reverse is None:
            T, k = int(self.config["diffusion_T"]), self.num_classes
            al, ab, be = (
                tf.constant(v, tf.float32)
                for v in (self.alphas, self.alpha_bars, self.betas)
            )
            model = self.diffusion

            @tf.function(reduce_retracing=True)
            def run(z, guide, seed):
                n = tf.shape(z)[0]
                y = tf.random.stateless_normal((n, k), tf.stack([seed, T + 1]))
                for step in tf.range(T, 0, -1):
                    eps = model([z, y, guide, tf.fill((n, 1), step)], training=False)
                    i = step - 1
                    coef = (1.0 - al[i]) / tf.maximum(tf.sqrt(1.0 - ab[i]), 1e-8)
                    y = (y - coef * eps) / tf.maximum(tf.sqrt(al[i]), 1e-8)
                    if step > 1:
                        noise = tf.random.stateless_normal(
                            (n, k), tf.stack([seed, step])
                        )
                        y += tf.sqrt(tf.maximum(be[i], 1e-8)) * noise
                return tf.nn.softmax(y, axis=-1)

            self._reverse = run
        return self._reverse

    def sample(self, x, n_samples=30, *, seed=None, chunk=1000, batch_size=256):
        """Draw (n_samples, n, classes) probabilities through reverse diffusion.

        Each draw samples z from the encoder's Gaussian, guides the chain with the
        classifier output on z_mu and starts from standard normal label noise.
        """
        if not isinstance(n_samples, int) or n_samples < 1:
            raise ValueError("n_samples must be a positive integer")
        rng = np.random.default_rng(seed)
        run = self._reverse_chain()
        x = np.asarray(x, dtype=np.float32)
        out = np.empty((n_samples, len(x), self.num_classes), dtype=np.float32)
        for s in range(0, len(x), chunk):
            parts = [self._head(f) for f in self._batches(x[s : s + chunk], batch_size)]
            mu = np.concatenate([p[0].numpy() for p in parts])
            std = np.exp(0.5 * np.concatenate([p[1].numpy() for p in parts]))
            guide = np.concatenate([p[2].numpy() for p in parts])
            m = len(mu)
            z = np.tile(mu, (n_samples, 1)) + np.tile(std, (n_samples, 1)) * (
                rng.standard_normal((n_samples * m, mu.shape[1]))
            )
            probs = run(
                tf.constant(z, tf.float32),
                tf.constant(np.tile(guide, (n_samples, 1)), tf.float32),
                tf.constant(int(rng.integers(2**31 - 1)), tf.int32),
            ).numpy()
            out[:, s : s + m] = probs.reshape(n_samples, m, -1)
        return out

    # ── training ─────────────────────────────────────────────────────────────
    def fit(
        self,
        x,
        y,
        x_target,
        *,
        validation=None,
        target_validation=None,
        stage1_epochs=20,
        stage2_epochs=20,
        batch_size=128,
        learning_rate=1e-3,
        seed=42,
        verbose=True,
    ):
        """Train stage 1 (VAE, classifier, domain adversary) then stage 2 (diffusion).

        x, y are labelled source patches with zero-based labels. x_target holds
        unlabelled patches of the same scene. The backbone stays frozen, so its
        features are computed once, as in the study. Raises FloatingPointError if the
        loss is no longer a finite number.
        """
        y = np.asarray(y)
        if (
            y.ndim != 1
            or len(y) != len(x)
            or y.min() < 0
            or y.max() >= self.num_classes
        ):
            raise ValueError("Use one zero-based class index per source patch")
        if len(x_target) < batch_size:
            raise ValueError("Need at least one full batch of target patches")
        rng = np.random.default_rng(seed)
        tf.random.set_seed(seed)

        def feats(a):
            return np.concatenate([f.numpy() for f in self._batches(a, 256)])

        f_src, f_tgt = feats(x), feats(x_target)
        f_val = None if validation is None else (feats(validation[0]), validation[1])
        f_tval = None if target_validation is None else feats(target_validation)
        y = y.astype(np.int32)
        k = self.num_classes
        w = WEIGHTS

        def batches():
            order = rng.permutation(len(f_src))
            for i in range(0, len(order), batch_size):
                yield order[i : i + batch_size]

        def target_batch():
            return f_tgt[rng.choice(len(f_tgt), batch_size, replace=False)]

        # Stage 1
        nets = (
            self.encoder,
            self.source_decoder,
            self.target_decoder,
            self.classifier,
            self.discriminator,
        )
        vars1 = [v for n in nets for v in n.trainable_variables]
        opt1 = keras.optimizers.Adam(learning_rate)

        @tf.function(reduce_retracing=True)
        def step1(fs, ys, ft):
            with tf.GradientTape() as tape:
                mu_s, lv_s, z_s = self.encoder(fs, training=True)
                mu_t, lv_t, z_t = self.encoder(ft, training=True)
                d_s = self.discriminator(z_s, training=True)
                d_t = self.discriminator(z_t, training=True)
                parts = {
                    "src_recon": _sse(fs, self.source_decoder(z_s, training=True)),
                    "tgt_recon": _sse(ft, self.target_decoder(z_t, training=True)),
                    "kl": _kl(mu_s, lv_s) + _kl(mu_t, lv_t),
                    "ce": tf.reduce_mean(
                        keras.losses.sparse_categorical_crossentropy(
                            ys, self.classifier(z_s, training=True)
                        )
                    ),
                    "domain": _bce(tf.zeros_like(d_s), d_s)
                    + _bce(tf.ones_like(d_t), d_t),
                }
                loss = tf.add_n([w[n] * v for n, v in parts.items()])
            opt1.apply_gradients(zip(tape.gradient(loss, vars1), vars1))
            return loss, parts

        history = {"stage1": [], "stage2": []}
        for epoch in range(stage1_epochs):
            losses = [
                float(step1(f_src[b], y[b], target_batch())[0]) for b in batches()
            ]
            row = {"epoch": epoch + 1, "loss": _finite_mean(losses, 1, epoch)}
            if f_val is not None:
                p = self._head(tf.constant(f_val[0]))[2].numpy()
                row["val_accuracy"] = float(np.mean(p.argmax(1) == f_val[1]))
            if f_tval is not None:
                _, _, z = self.encoder(f_tval, training=False)
                row["val_tgt_recon"] = float(
                    _sse(f_tval, self.target_decoder(z, training=False))
                )
            history["stage1"].append(row)
            if verbose:
                print("DAPM stage 1", row)

        # Stage 2
        ab = tf.constant(self.alpha_bars, tf.float32)
        T = int(self.config["diffusion_T"])
        opt2 = keras.optimizers.Adam(learning_rate)
        vars2 = self.diffusion.trainable_variables

        def diffusion_loss(f, y0, t, training):
            mu, _, z = self.encoder(f, training=False)
            guide = tf.stop_gradient(self.classifier(mu, training=False))
            if y0 is None:
                y0 = guide
            a = tf.reshape(tf.gather(ab, tf.squeeze(t, -1) - 1), (-1, 1))
            eps = tf.random.normal(tf.shape(y0))
            y_t = tf.sqrt(a) * y0 + tf.sqrt(1.0 - a) * eps
            pred = self.diffusion([z, y_t, guide, t], training=training)
            return tf.reduce_mean(tf.reduce_sum(tf.square(eps - pred), -1))

        @tf.function(reduce_retracing=True)
        def step2(fs, ys, ts, ft, tt):
            with tf.GradientTape() as tape:
                loss = diffusion_loss(
                    fs, tf.one_hot(ys, k), ts, True
                ) + TARGET_DIFFUSION_WEIGHT * diffusion_loss(ft, None, tt, True)
            opt2.apply_gradients(zip(tape.gradient(loss, vars2), vars2))
            return loss

        def steps(n):
            return rng.integers(1, T + 1, size=(n, 1)).astype(np.int32)

        for epoch in range(stage2_epochs):
            losses = [
                float(
                    step2(
                        f_src[b], y[b], steps(len(b)), target_batch(), steps(batch_size)
                    )
                )
                for b in batches()
            ]
            row = {"epoch": epoch + 1, "diff_loss": _finite_mean(losses, 2, epoch)}
            if f_val is not None:
                fv, yv = f_val
                row["val_diff_loss"] = float(
                    diffusion_loss(
                        tf.constant(fv),
                        tf.one_hot(yv.astype(np.int32), k),
                        tf.constant(steps(len(fv))),
                        False,
                    )
                )
            history["stage2"].append(row)
            if verbose:
                print("DAPM stage 2", row)
        self.history_ = history
        return self

    # ── persistence ──────────────────────────────────────────────────────────
    def _warm(self):
        f = tf.zeros((1, self.feature_dim))
        _, _, z = self.encoder(f, training=False)
        p = self.classifier(z, training=False)
        self.source_decoder(z)
        self.target_decoder(z)
        self.discriminator(z)
        self.diffusion([z, p, p, tf.ones((1, 1), tf.int32)], training=False)

    def save(self, folder, prefix):
        """Write study-named weight files and a JSON config."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self._warm()
        paths = {}
        for part in PARTS:
            path = folder / f"{prefix}_dapm_full_{part}.weights.h5"
            getattr(self, part).save_weights(str(path))
            paths[part] = str(path)
        cfg = {
            "model_key": prefix,
            "feature_dim": self.feature_dim,
            "num_classes": self.num_classes,
            **self.config,
            "weights": paths,
        }
        (folder / f"{prefix}_dapm_full_config.json").write_text(
            json.dumps(cfg, indent=2)
        )
        return self

    @classmethod
    def load(
        cls,
        backbone,
        folder,
        prefix,
        *,
        config=None,
        parts=("encoder", "classifier", "diffusion"),
    ):
        """Restore a model saved by :meth:`save` or by the study's stage 08 notebook.

        config is a path or dict; by default ``{prefix}_dapm_full_config.json`` in folder.
        Only the parts needed for inference are loaded unless parts says otherwise.
        """
        folder = Path(folder)
        if config is None:
            config = folder / f"{prefix}_dapm_full_config.json"
        if not isinstance(config, dict):
            config = json.loads(Path(config).read_text())
        settings = {k: config[k] for k in DEFAULTS if k in config}
        # Models saved before there was a limit were trained without one.
        limit = config.get("max_logvar")
        model = cls(backbone, int(config["num_classes"]), max_logvar=limit, **settings)
        if model.feature_dim != int(config["feature_dim"]):
            raise ValueError("Backbone features do not match the saved DAPM")
        model._warm()
        for part in parts:
            getattr(model, part).load_weights(
                str(folder / f"{prefix}_dapm_full_{part}.weights.h5")
            )
        return model

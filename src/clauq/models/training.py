"""Training recipes of the study: baseline (stage 00), deep ensembles (stage 03) and
CREDIT distillation (stage 04).

Adapted from Danesh Selwal's Apache-2.0 Classification_Uncertainty_Quantification_Analysis
notebooks. AlexNet uses Adagrad with a cosine learning rate between 0.02 and 0.005
and unshuffled batches. GFNet and ViT use AdamW (weight decay 1e-4, clipnorm 1) with
cosine decay from 3e-4 to 5% of it and label smoothing 0.05. Batches hold 128
patches and training runs 100 epochs. GPU training is not bit-reproducible, so a
retrained model matches the study only up to run-to-run variation.
Requires TensorFlow (``pip install "clauq[models]"``).
"""

import random
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from ..ensemble.credit import CREDIT_BOUNDS
from .backbones import build_model

BATCH_SIZE = 128
EPOCHS = 100
LEARNING_RATE = 3e-4
ALEXNET_LR = (0.01, 0.02, 0.005)  # start, max, min
# The study's stage 04 notebooks train the Adam students at 3e-4, except these scenes.
CREDIT_LEARNING_RATE = {"indian_pines": 1e-4, "pavia_university": 1e-4}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _alexnet_schedule(epochs):
    start, high, low = ALEXNET_LR

    def lr(epoch, _=None):
        if epochs <= 1:
            return start
        return float(
            low + (high - low) * 0.5 * (1 + np.cos(np.pi * epoch / (epochs - 1)))
        )

    return lr


def compile_study(model, name, n_train, *, epochs=EPOCHS, batch_size=BATCH_SIZE):
    """Compile with the study's optimiser and loss. Returns (callbacks, one_hot, shuffle)."""
    if name == "AlexNet":
        model.compile(
            optimizer=keras.optimizers.Adagrad(learning_rate=ALEXNET_LR[0]),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        return (
            [keras.callbacks.LearningRateScheduler(_alexnet_schedule(epochs))],
            False,
            False,
        )
    steps = int(np.ceil(n_train / batch_size)) * epochs
    schedule = keras.optimizers.schedules.CosineDecay(
        LEARNING_RATE, max(1, steps), alpha=0.05
    )
    model.compile(
        optimizer=keras.optimizers.AdamW(
            learning_rate=schedule, weight_decay=1e-4, clipnorm=1.0
        ),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    return [], True, True


def _check(x, y, num_classes):
    x, y = np.asarray(x, np.float32), np.asarray(y)
    if x.ndim != 4 or y.shape != (len(x),) or y.dtype.kind not in "iu":
        raise ValueError("Expected NHWC patches and one integer label each")
    if y.min() < 0 or y.max() >= num_classes:
        raise ValueError("Labels must be zero-based class indices")
    return x, y


def train_backbone(
    name,
    x,
    y,
    validation,
    num_classes,
    *,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    seed=42,
    checkpoint=None,
    verbose=0,
):
    """Stage 00: train one study backbone and restore its best validation epoch.

    AlexNet keeps the epoch with the highest validation accuracy, GFNet and ViT the
    lowest validation loss. checkpoint is a ``.keras`` path (a temporary file if None).
    """
    x, y = _check(x, y, num_classes)
    xv, yv = _check(*validation, num_classes)
    seed_everything(seed)
    keras.backend.clear_session()
    model = build_model(name, x.shape[1:], num_classes)
    callbacks, one_hot, shuffle = compile_study(
        model, name, len(x), epochs=epochs, batch_size=batch_size
    )
    if checkpoint is None:
        import tempfile

        checkpoint = Path(tempfile.mkdtemp()) / f"{name}_best.weights.h5"
    checkpoint = Path(checkpoint)
    monitor = ("val_accuracy", "max") if name == "AlexNet" else ("val_loss", "min")
    weights_only = checkpoint.name.endswith(".weights.h5")
    callbacks.append(
        keras.callbacks.ModelCheckpoint(
            str(checkpoint),
            monitor=monitor[0],
            mode=monitor[1],
            save_best_only=True,
            save_weights_only=weights_only,
        )
    )
    enc = (
        (lambda t: keras.utils.to_categorical(t, num_classes))
        if one_hot
        else (lambda t: t)
    )
    history = model.fit(
        x,
        enc(y),
        validation_data=(xv, enc(yv)),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        shuffle=shuffle,
        verbose=verbose,
    )
    model.load_weights(str(checkpoint))
    model.history_ = history.history
    return model


def train_ensemble(
    name,
    x,
    y,
    validation,
    num_classes,
    *,
    members=5,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    seed=42,
    folder=None,
    verbose=0,
):
    """Stage 03: train members with seeds seed+1 ... seed+members and keep final weights.

    With folder, each member is saved as ``{name}_ens_{i}_final.keras`` like the study.
    """
    x, y = _check(x, y, num_classes)
    xv, yv = _check(*validation, num_classes)
    out = []
    for i in range(1, members + 1):
        seed_everything(seed + i)
        keras.backend.clear_session()
        model = build_model(name, x.shape[1:], num_classes)
        callbacks, one_hot, shuffle = compile_study(
            model, name, len(x), epochs=epochs, batch_size=batch_size
        )
        enc = (
            (lambda t: keras.utils.to_categorical(t, num_classes))
            if one_hot
            else (lambda t: t)
        )
        history = model.fit(
            x,
            enc(y),
            validation_data=(xv, enc(yv)),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            shuffle=shuffle,
            verbose=verbose,
        )
        model.history_ = history.history
        if folder is not None:
            Path(folder).mkdir(parents=True, exist_ok=True)
            key = {"AlexNet": "AlexNet_CNN", "ViT": "ViT_UNet"}.get(name, name)
            model.save(Path(folder) / f"{key}_ens_{i}_final.keras")
        out.append(model)
    return out


def member_probabilities(models, x, batch_size=1024):
    """Stack member softmax outputs as (members, samples, classes)."""
    x = np.asarray(x, np.float32)
    return np.stack([m.predict(x, batch_size=batch_size, verbose=0) for m in models])


@keras.utils.register_keras_serializable("clauq")
class BoundAroundMean(layers.Layer):
    """A lower or upper bound that cannot cross the class probabilities.

    Takes p_star and a share from 0 to 1. The lower bound is that share of p_star, the
    upper bound adds that share of the room up to 1. No gradient goes back to p_star,
    so the bounds do not change the class probabilities they are built on.
    """

    def __init__(self, upper=False, **kwargs):
        super().__init__(**kwargs)
        self.upper = upper

    def call(self, inputs):
        p, share = inputs
        p = tf.stop_gradient(p)
        return p + (1 - p) * share if self.upper else p * share

    def compute_output_shape(self, input_shape):
        return input_shape[0]

    def get_config(self):
        return {**super().get_config(), "upper": self.upper}


def credit_student(name, input_shape, num_classes, *, bounds="separate"):
    """CREDIT student: a fresh study backbone with four heads on its penultimate layer.

    bounds is ``separate`` (p_low and delta_p have their own outputs, as in the study)
    or ``around_mean`` (p_low and p_high are built around p_star, see
    :class:`BoundAroundMean`). The heads of ``separate`` are created in the study's order
    so its ``*_CREDIT_best.keras`` weights load.
    """
    if bounds not in CREDIT_BOUNDS:
        raise ValueError(f"bounds must be one of {CREDIT_BOUNDS}")
    base = build_model(name, input_shape, num_classes)
    f = base.layers[-2].output
    if bounds == "around_mean":
        p_star = layers.Dense(num_classes, activation="softmax", name="p_star")(f)
        outputs = {"p_star": p_star}
        for key in ("p_low", "p_high"):
            share = layers.Dense(
                num_classes, activation="sigmoid", name=f"{key}_share"
            )(f)
            bound = BoundAroundMean(upper=key == "p_high", name=key)
            outputs[key] = bound([p_star, share])
        outputs["au"] = layers.Dense(1, activation="sigmoid", name="au")(f)
        return keras.Model(base.input, outputs, name="CREDIT_Student")
    outputs = {
        "p_star": layers.Dense(num_classes, activation="softmax", name="p_star")(f),
        "delta_p": layers.Dense(num_classes, activation="sigmoid", name="delta_p")(f),
        "p_low": layers.Dense(num_classes, activation="sigmoid", name="p_low")(f),
        "au": layers.Dense(1, activation="sigmoid", name="au")(f),
    }
    return keras.Model(base.input, outputs, name="CREDIT_Student")


def train_credit(
    name,
    x,
    targets,
    validation,
    num_classes,
    *,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    seed=42,
    checkpoint=None,
    verbose=0,
    learning_rate=LEARNING_RATE,
    bounds="separate",
):
    """Stage 04: distil ensemble targets into a CREDIT student.

    targets and the second item of validation are dicts from
    :func:`clauq.ensemble.credit_targets`. Losses: KL on p_star (weight 1) and
    squared error on p_low, delta_p and au (weight 0.5 each). AlexNet uses Adagrad
    at 0.01, the others Adam at learning_rate (3e-4; the study used 1e-4 on the scenes
    in :data:`CREDIT_LEARNING_RATE`). The best validation loss is restored.

    With ``bounds="separate"``, the study's student, the lower bound of a class can stay
    near 0 although the student predicts that class. ``bounds="around_mean"`` builds
    both bounds around p_star and trains them with cross-entropy (weight 0.5 each).
    """
    x = np.asarray(x, np.float32)
    xv, tv = validation
    if bounds == "around_mean":
        targets, tv = (
            {**t, "p_high": np.asarray(t["p_low"]) + np.asarray(t["delta_p"])}
            for t in (targets, tv)
        )
        losses = {
            "p_low": keras.losses.BinaryCrossentropy(),
            "p_high": keras.losses.BinaryCrossentropy(),
        }
    else:
        losses = {
            "p_low": keras.losses.MeanSquaredError(),
            "delta_p": keras.losses.MeanSquaredError(),
        }
    losses = {
        "p_star": keras.losses.KLDivergence(),
        **losses,
        "au": keras.losses.MeanSquaredError(),
    }
    seed_everything(seed)
    keras.backend.clear_session()
    student = credit_student(name, x.shape[1:], num_classes, bounds=bounds)
    student.compile(
        optimizer=keras.optimizers.Adagrad(learning_rate=0.01)
        if name == "AlexNet"
        else keras.optimizers.Adam(learning_rate=learning_rate),
        loss=losses,
        loss_weights={k: 1.0 if k == "p_star" else 0.5 for k in losses},
    )

    def data(a, t, shuffle):
        ds = tf.data.Dataset.from_tensor_slices(
            (
                np.asarray(a, np.float32),
                {k: np.asarray(t[k], np.float32) for k in losses},
            )
        )
        if shuffle:
            ds = ds.shuffle(1024, seed=seed)
        return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    if checkpoint is None:
        import tempfile

        checkpoint = Path(tempfile.mkdtemp()) / f"{name}_CREDIT_best.weights.h5"
    checkpoint = Path(checkpoint)
    history = student.fit(
        data(x, targets, True),
        validation_data=data(xv, tv, False),
        epochs=epochs,
        verbose=verbose,
        callbacks=[
            keras.callbacks.ModelCheckpoint(
                str(checkpoint),
                monitor="val_loss",
                mode="min",
                save_best_only=True,
                save_weights_only=checkpoint.name.endswith(".weights.h5"),
            )
        ],
    )
    student.load_weights(str(checkpoint))
    student.history_ = history.history
    return student


def credit_predict(student, x, batch_size=BATCH_SIZE):
    """Return p_star, p_low, delta_p and au of a student as NumPy arrays."""
    out = student.predict(np.asarray(x, np.float32), batch_size=batch_size, verbose=0)
    out = {k: np.asarray(v) for k, v in out.items()}
    if "p_high" in out:
        out["delta_p"] = out.pop("p_high") - out["p_low"]
    return out

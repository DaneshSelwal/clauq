"""Seven-head study classifiers for Multi-CP (study stages 06, 07 and 11).

Adapted from Danesh Selwal's Apache-2.0 Classification_Uncertainty_Quantification_Analysis
stage 06 notebook. These are the study's multi-head AlexNet, GFNet and ViT-UNet. The
GFNet and ViT here use the older layer classes of that notebook, not the stage 00
backbones in :mod:`clauq.models`. Class and attribute names are kept, so the study's
``*_MultiHead_best.keras`` checkpoints load with :func:`load_multihead`.
Requires TensorFlow (``pip install "clauq[models]"``).
"""

import math
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import activations, layers

HEADS = 7
BATCH_SIZE = 128
EPOCHS = 100


class GF_MLP(layers.Layer):
    def __init__(self, in_features, out_features, drop=0.0, **kwargs):
        super().__init__(**kwargs)
        self.in_features = in_features
        self.out_features = out_features
        self.drop = drop
        self.mlp_1 = layers.Dense(
            in_features, activation=activations.gelu, use_bias=False
        )
        self.drop_1 = layers.Dropout(drop)
        self.mlp_2 = layers.Dense(
            out_features, activation=activations.gelu, use_bias=False
        )
        self.drop_2 = layers.Dropout(drop)

    def call(self, x):
        return self.drop_2(self.mlp_2(self.drop_1(self.mlp_1(x))))

    def get_config(self):
        return {
            **super().get_config(),
            "in_features": self.in_features,
            "out_features": self.out_features,
            "drop": self.drop,
        }


class GF_DropPath(layers.Layer):
    def __init__(self, drop_prob=0.0, training=False, **kwargs):
        super().__init__(**kwargs)
        self.drop_prob = drop_prob
        self.training = training

    def call(self, x, **kwargs):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1 - self.drop_prob
        shape = (tf.shape(x)[0],) + (1,) * (len(x.shape) - 1)
        mask = tf.floor(keep + tf.random.uniform(shape, dtype=x.dtype))
        return x / keep * mask

    def get_config(self):
        return {
            **super().get_config(),
            "drop_prob": self.drop_prob,
            "training": self.training,
        }


class GF_Expand_Dims(layers.Layer):
    def __init__(self, ndim, **kwargs):
        super().__init__(**kwargs)
        self.ndim = ndim

    def call(self, x):
        return tf.expand_dims(x, axis=self.ndim)

    def get_config(self, **kwargs):
        return {**super().get_config(), "ndim": self.ndim}


class GF_Patches(layers.Layer):
    def __init__(self, patch_size=3, hidden_dim=256, patch_method="extract", **kwargs):
        super().__init__(**kwargs)
        self.patch_size = patch_size
        self.hidden_dim = hidden_dim
        self.patch_method = patch_method.lower()
        if self.patch_method != "extract":
            raise ValueError("Only patch_method='extract' is supported")

    def call(self, images):
        n = tf.shape(images)[0]
        p = tf.image.extract_patches(
            images=images,
            sizes=[1, self.patch_size, self.patch_size, 1],
            strides=[1, self.patch_size, self.patch_size, 1],
            rates=[1, 1, 1, 1],
            padding="VALID",
        )
        return tf.reshape(p, [n, -1, p.shape[-1]])

    def get_config(self):
        return {
            **super().get_config(),
            "patch_size": self.patch_size,
            "hidden_dim": self.hidden_dim,
            "patch_method": self.patch_method,
        }


class GF_PatchEncoder(layers.Layer):
    def __init__(self, num_patches, projection_dim, **kwargs):
        super().__init__(**kwargs)
        self.num_patches = num_patches
        self.projection_dim = projection_dim
        self.projection = layers.Dense(units=projection_dim)
        self.position_embedding = layers.Embedding(
            input_dim=num_patches, output_dim=projection_dim
        )

    def call(self, patch, **kwargs):
        positions = tf.range(start=0, limit=self.num_patches, delta=1)
        return self.projection(patch) + self.position_embedding(positions)

    def get_config(self, **kwargs):
        return {
            **super().get_config(),
            "num_patches": self.num_patches,
            "projection_dim": self.projection_dim,
        }


class GF_GlobalFilter(layers.Layer):
    """rfft2d over the token grid, learned complex weights, irfft2d."""

    def __init__(self, patch_size, dim, **kwargs):
        super().__init__(**kwargs)
        self.patch_size = patch_size
        self.dim = dim

    def build(self, input_shape):
        self.complex_weight = self.add_weight(
            name="complex_weight",
            shape=(input_shape[-1], self.patch_size, self.patch_size // 2 + 1, 2),
            initializer=tf.random_uniform_initializer(),
            trainable=True,
        )
        super().build(input_shape)

    def call(self, x, **kwargs):
        _, n, c = x.shape
        a = int(math.sqrt(n))
        x = tf.transpose(tf.reshape(x, [-1, a, a, c]), [0, 3, 1, 2])
        x = tf.signal.rfft2d(x)
        w = tf.dtypes.complex(self.complex_weight[..., 0], self.complex_weight[..., -1])
        x = tf.signal.irfft2d(x * w, fft_length=[a, a])
        return tf.reshape(tf.transpose(x, [0, 2, 3, 1]), [-1, n, c])

    def get_config(self, **kwargs):
        return {**super().get_config(), "patch_size": self.patch_size, "dim": self.dim}


class GF_Block(layers.Layer):
    def __init__(
        self, patch_size=3, dim=512, mlp_ratio=4.0, drop=0.0, drop_path=0.0, **kwargs
    ):
        super().__init__(**kwargs)
        self.patch_size = patch_size
        self.dim = dim
        self.mlp_ratio = mlp_ratio
        self.drop = drop
        self.drop_path_rate = drop_path
        self.norm1 = layers.LayerNormalization(axis=-1)
        self.filter = GF_GlobalFilter(patch_size, dim)
        self.drop_path = GF_DropPath(drop_path)
        self.norm2 = layers.LayerNormalization(axis=-1)
        self.mlp = GF_MLP(in_features=int(dim * mlp_ratio), out_features=dim, drop=drop)

    def call(self, x):
        # The study's block feeds the filter branch straight into the MLP branch.
        return x + self.drop_path(self.mlp(self.norm2(self.filter(self.norm1(x)))))

    def get_config(self):
        return {
            **super().get_config(),
            "patch_size": self.patch_size,
            "dim": self.dim,
            "mlp_ratio": self.mlp_ratio,
            "drop": self.drop,
            "drop_path": self.drop_path_rate,
        }


class ViT_Patches(layers.Layer):
    def __init__(self, patch_size, embed_dim=768, **kwargs):
        super().__init__(**kwargs)
        self.patch_size = patch_size
        self.embed_dim = embed_dim

    def build(self, input_shape):
        self.projection = layers.Dense(self.embed_dim)

    def call(self, images):
        n = tf.shape(images)[0]
        p = tf.image.extract_patches(
            images=images,
            sizes=[1, self.patch_size, self.patch_size, 1],
            strides=[1, self.patch_size, self.patch_size, 1],
            rates=[1, 1, 1, 1],
            padding="VALID",
        )
        return self.projection(tf.reshape(p, [n, -1, p.shape[-1]]))

    def get_config(self):
        return {
            **super().get_config(),
            "patch_size": self.patch_size,
            "embed_dim": self.embed_dim,
        }


class ViT_PatchEncoder(layers.Layer):
    def __init__(self, num_patches, projection_dim, **kwargs):
        super().__init__(**kwargs)
        self.num_patches = num_patches
        self.projection_dim = projection_dim
        self.projection = layers.Dense(units=projection_dim)
        self.position_embedding = layers.Embedding(
            input_dim=num_patches + 1, output_dim=projection_dim
        )
        self.cls_token = self.add_weight(
            name="cls_token",
            shape=(1, 1, projection_dim),
            initializer=tf.zeros_initializer(),
            trainable=True,
        )

    def call(self, patch, **kwargs):
        n = tf.shape(patch)[0]
        x = tf.concat(
            [tf.repeat(self.cls_token, repeats=n, axis=0), self.projection(patch)],
            axis=1,
        )
        return x + self.position_embedding(tf.range(0, self.num_patches + 1, 1))

    def get_config(self):
        return {
            **super().get_config(),
            "num_patches": self.num_patches,
            "projection_dim": self.projection_dim,
        }


class ViT_Weighted_add(layers.Layer):
    def __init__(self, name, **kwargs):
        super().__init__(**kwargs)
        self.wt_name = name

    def build(self, input_shape):
        self.w = self.add_weight(
            name="weighted_add_" + str(self.wt_name),
            shape=(1,),
            initializer=tf.random_normal_initializer(),
            trainable=True,
        )

    def call(self, input_1, input_2):
        return input_1 * self.w + input_2 * (1.0 - self.w)

    def get_config(self):
        return {**super().get_config(), "wt_name": self.wt_name}


class ViT_TransFormer(layers.Layer):
    def __init__(self, layer_num, num_heads, projection_dim, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.layer_num = layer_num
        self.num_heads = num_heads
        self.projection_dim = projection_dim
        self.dropout = dropout

    def build(self, input_shape):
        i = self.layer_num
        self.norm1 = layers.LayerNormalization(epsilon=1e-6, name=f"ln1_{i}")
        self.norm2 = layers.LayerNormalization(epsilon=1e-6, name=f"ln2_{i}")
        self.add1 = ViT_Weighted_add(f"transformer_1_{i}")
        self.add2 = ViT_Weighted_add(f"transformer_2_{i}")
        self.mha = layers.MultiHeadAttention(
            num_heads=self.num_heads,
            key_dim=self.projection_dim,
            dropout=self.dropout,
            name=f"mha_{i}",
        )
        self.dense1 = layers.Dense(self.projection_dim * 2, activation=activations.gelu)
        self.drop1 = layers.Dropout(self.dropout)
        self.dense2 = layers.Dense(self.projection_dim, activation=activations.gelu)
        self.drop2 = layers.Dropout(self.dropout)

    def call(self, inputs, training=None):
        x1 = self.norm1(inputs)
        x1 = self.add1(self.mha(x1, x1, training=training), inputs)
        x2 = self.drop1(self.dense1(self.norm2(x1)), training=training)
        x2 = self.drop2(self.dense2(x2), training=training)
        return self.add2(x2, x1)

    def get_config(self):
        return {
            **super().get_config(),
            "layer_num": self.layer_num,
            "num_heads": self.num_heads,
            "projection_dim": self.projection_dim,
            "dropout": self.dropout,
        }


class ViT_TransFormer_Block(layers.Layer):
    """Transformer stack with mirrored (U-Net style) skip connections."""

    def __init__(self, num_layers, num_heads, projection_dim, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.projection_dim = projection_dim
        self.dropout = dropout

    def build(self, input_shape):
        self.Blocks = [
            ViT_TransFormer(i, self.num_heads, self.projection_dim, self.dropout)
            for i in range(self.num_layers)
        ]

    def call(self, inputs, training=None):
        kept, x = [], inputs
        for i in range(self.num_layers):
            x = self.Blocks[i](x, training=training)
            if i <= self.num_layers // 2:
                kept.append(x)
            else:
                x = x + kept[self.num_layers - i - 1]
        return x

    def get_config(self):
        return {
            **super().get_config(),
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "projection_dim": self.projection_dim,
            "dropout": self.dropout,
        }


class ViT_Class_Token_Norm(layers.Layer):
    def __init__(self, eps=1e-6, **kwargs):
        super().__init__(**kwargs)
        self.eps = eps
        self.norm = layers.LayerNormalization(epsilon=self.eps)

    def call(self, inputs):
        return self.norm(inputs)[:, 0, :]

    def get_config(self):
        return {**super().get_config(), "eps": self.eps}


CUSTOM_OBJECTS = {
    c.__name__: c
    for c in (
        GF_MLP,
        GF_DropPath,
        GF_Expand_Dims,
        GF_Patches,
        GF_PatchEncoder,
        GF_GlobalFilter,
        GF_Block,
        ViT_Patches,
        ViT_PatchEncoder,
        ViT_Weighted_add,
        ViT_TransFormer,
        ViT_TransFormer_Block,
        ViT_Class_Token_Norm,
    )
}


def _heads(x, num_classes, heads):
    return [
        layers.Dense(
            num_classes, activation="softmax", dtype="float32", name=f"head_{i + 1}"
        )(x)
        for i in range(heads)
    ]


def build_multihead(name, input_shape, num_classes, *, heads=HEADS, dropout_rate=0.25):
    """Build the study's multi-head AlexNet, GFNet or ViT (ViT-UNet) with shared trunk."""
    inp = keras.Input(shape=input_shape)
    if name == "AlexNet":
        x = inp
        for f in (96, 256, 384, 384, 256):
            x = layers.Conv2D(f, (3, 3), activation="relu", padding="same")(x)
        x = layers.MaxPooling2D((2, 2), strides=(2, 2), padding="same")(x)
        x = layers.Flatten()(x)
        for i, units in enumerate((4096, 1024, 256)):
            x = layers.Dense(units, activation="relu")(x)
            x = layers.Dropout(dropout_rate, name=f"TRAIN_DROPOUT_{i + 1}")(x)
        x = layers.Dense(32, activation="relu")(x)
        return keras.Model(inp, _heads(x, num_classes, heads), name="MultiHead_AlexNet")
    if name == "GFNet":
        x = GF_Patches(3)(inp)
        x = GF_PatchEncoder(9, 512)(x)
        x = layers.Dropout(dropout_rate, name="TRAIN_DROPOUT_1")(x)
        for _ in range(12):
            x = GF_Block(patch_size=3, dim=512, mlp_ratio=4, drop=dropout_rate)(x)
        x = layers.Dropout(dropout_rate, name="TRAIN_DROPOUT_2")(x)
        x = layers.LayerNormalization()(x)
        x = GF_Expand_Dims(ndim=2)(x)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Flatten()(x)
        x = layers.Dropout(dropout_rate, name="TRAIN_DROPOUT_3")(x)
        return keras.Model(inp, _heads(x, num_classes, heads), name="MultiHead_GFNet")
    if name == "ViT":
        x = ViT_Patches(3, embed_dim=256)(inp)
        x = ViT_PatchEncoder(9, 256)(x)
        x = ViT_TransFormer_Block(12, 4, 256, 0.1)(x)
        x = layers.Dropout(dropout_rate, name="TRAIN_DROPOUT_1")(x)
        x = ViT_Class_Token_Norm(eps=1e-6)(x)
        x = layers.Dense(512, activation=activations.gelu)(x)
        x = layers.Dropout(dropout_rate, name="TRAIN_DROPOUT_3")(x)
        x = layers.Dense(256, activation=activations.gelu)(x)
        x = layers.Dense(128, activation=activations.gelu)(x)
        x = layers.Dropout(dropout_rate, name="TRAIN_DROPOUT_5")(x)
        x = layers.Dense(64, activation=activations.gelu)(x)
        x = layers.Dropout(dropout_rate, name="TRAIN_DROPOUT_6")(x)
        return keras.Model(inp, _heads(x, num_classes, heads))
    raise ValueError("Expected AlexNet, GFNet or ViT")


def load_multihead(path):
    """Load a study multi-head checkpoint. Only open files you trust (unsafe mode)."""
    return keras.models.load_model(
        str(path), custom_objects=CUSTOM_OBJECTS, compile=False, safe_mode=False
    )


def head_probabilities(model, x, batch_size=BATCH_SIZE):
    """Return per-head softmax outputs shaped (heads, samples, classes)."""
    out = model.predict(np.asarray(x, np.float32), batch_size=batch_size, verbose=0)
    return np.stack(out if isinstance(out, list | tuple) else [out])


def _schedule(name, epochs):
    high, low = (0.02, 0.005) if name == "AlexNet" else (6e-4, 1e-7)

    def lr(epoch, _=None):
        if epochs <= 1:
            return high
        return float(
            low + (high - low) * 0.5 * (1 + math.cos(math.pi * epoch / (epochs - 1)))
        )

    return lr


def train_multihead(
    name,
    x,
    y,
    validation,
    num_classes,
    *,
    heads=HEADS,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    seed=42,
    checkpoint=None,
    verbose=0,
):
    """Stage 06: train all heads on the same labels with the study's schedule.

    Every head gets sparse cross-entropy. AlexNet uses Adagrad, GFNet and ViT Adam, with
    a cosine learning rate per epoch (0.02 to 0.005, or 6e-4 to 1e-7). Batches are not
    shuffled. The epoch with the best validation accuracy of head 1 is restored.
    """
    from .training import seed_everything

    x = np.asarray(x, np.float32)
    y = np.asarray(y)
    xv, yv = np.asarray(validation[0], np.float32), np.asarray(validation[1])
    seed_everything(seed)
    keras.backend.clear_session()
    model = build_multihead(name, x.shape[1:], num_classes, heads=heads)
    model.compile(
        optimizer=keras.optimizers.Adagrad(0.01)
        if name == "AlexNet"
        else keras.optimizers.Adam(3e-6),
        loss=["sparse_categorical_crossentropy"] * heads,
        metrics=["accuracy"] * heads,
    )
    if checkpoint is None:
        import tempfile

        checkpoint = Path(tempfile.mkdtemp()) / f"{name}_MultiHead_best.weights.h5"
    checkpoint = Path(checkpoint)
    history = model.fit(
        x,
        [y] * heads,
        validation_data=(xv, [yv] * heads),
        batch_size=batch_size,
        epochs=epochs,
        shuffle=False,
        verbose=verbose,
        callbacks=[
            keras.callbacks.ModelCheckpoint(
                str(checkpoint),
                monitor="val_head_1_accuracy",
                mode="max",
                save_best_only=True,
                save_weights_only=checkpoint.name.endswith(".weights.h5"),
            ),
            keras.callbacks.LearningRateScheduler(_schedule(name, epochs)),
        ],
    )
    model.load_weights(str(checkpoint))
    model.history_ = history.history
    return model

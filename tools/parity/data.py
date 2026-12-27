"""Small fixed inputs shared by the 0.2.0 cases and the method classes."""

import numpy as np

ALPHAS = (0.05, 0.1, 0.3)
CLASSES = 5


def labels_from(rng, p):
    return (p.cumsum(-1) > rng.random((*p.shape[:-1], 1))).argmax(-1)


def tabular():
    rng = np.random.default_rng(10)
    cal = rng.dirichlet(np.full(CLASSES, 0.6), 400)
    test = rng.dirichlet(np.full(CLASSES, 0.6), 150)
    # Repeated and tied rows exercise the order statistics.
    cal[:20] = cal[20:40]
    test[:5] = 1 / CLASSES
    return cal, labels_from(rng, cal), test, labels_from(rng, test)


def heads(n_heads=3):
    cal, y_cal, test, y_test = tabular()
    rng = np.random.default_rng(11)

    def noisy(p):
        noise = rng.dirichlet(np.ones(CLASSES), (n_heads, len(p)))
        return 0.8 * p + 0.2 * noise

    return noisy(cal), y_cal, noisy(test), y_test


def draws():
    rng = np.random.default_rng(12)
    base = rng.dirichlet(np.full(CLASSES, 0.8), 120)
    return 0.6 * base + 0.4 * rng.dirichlet(np.ones(CLASSES), (6, 120))


def scene():
    """Probabilities, labels and the masks of a simulated 70 x 60 scene."""
    rng = np.random.default_rng(13)
    row, col = np.indices((70, 60))
    y = 1 + (row // 17 + col // 13) % 4
    logits = np.eye(4)[y - 1] * 2 + rng.normal(0, 1, (*y.shape, 4))
    p = np.exp(logits) / np.exp(logits).sum(-1, keepdims=True)
    y[rng.random(y.shape) < 0.2] = 0
    cal = (row // 5 + col // 5) % 3 == 0
    return p, y, cal & (y > 0), ~cal & (y > 0)


def classification():
    rng = np.random.default_rng(14)
    centres = rng.normal(0, 1.5, (3, 4))
    y = rng.integers(0, 3, 500)
    x = centres[y] + rng.normal(size=(500, 4))
    names = np.array(["maize", "rice", "wheat"])
    return x[:350], names[y[:350]], x[350:], names[y[350:]]


def patches(n=48, bands=3, classes=3, size=9):
    rng = np.random.default_rng(15)
    y = rng.integers(0, classes, n)
    x = rng.normal(0, 0.3, (n, size, size, bands)).astype("float32")
    x[..., 0] += y[:, None, None]
    target = rng.normal(0, 0.3, (40, size, size, bands)).astype("float32")
    return x, y, target


DAPM_SETTINGS = {
    "latent_dim": 4,
    "decoder_hidden_dim": 8,
    "classifier_hidden_dim": 8,
    "discriminator_hidden_dim": 8,
    "diffusion_hidden_dim": 8,
    "diffusion_T": 5,
}

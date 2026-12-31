"""Train the networks of a run and keep their probabilities for every sample."""

from __future__ import annotations

import numpy as np

from .._optional import require
from .config import MODELS, STUDY_NETWORKS, in_part, sklearn_classifier, slug
from .data import array_sha256, read_array
from .store import StepMismatch, logger


class Trainer:
    """Trains what a run needs, one saved step at a time.

    :meth:`outputs` gives the probabilities of one model for every sample. A step that
    is already in the store is read from there.
    """

    def __init__(self, config, data, split, samples, store):
        self.config, self.data, self.split = config, data, split
        self.samples, self.store = samples, store
        self.specs = config.network_specs()
        self.classes = len(split.classes)
        self.failed = {}

    # ── the steps ────────────────────────────────────────────────────────────
    def _common(self, name, **more):
        """Return what every training step depends on."""
        c = self.config
        model, params = self.specs[name]
        out = {
            "data": self.data.sha256,
            "split": self.split.checksum,
            "scaling": c.scaling,
            "network": model,
            "seed": c.seed,
            **more,
        }
        if c.scaling == "percentile":
            out["percentiles"] = list(c.percentiles)
        if self.data.is_image:
            out["patch_size"] = c.patch_size
        if model in STUDY_NETWORKS:
            out |= {"epochs": c.epochs, "batch_size": c.batch_size}
        else:
            out["params"] = params
        return out

    def _settings(self, name, step):
        c, more = self.config, {"step": step}
        if step == "credit":
            more["learning_rate"] = c.credit_learning_rate
            # Only noted if new: steps from before this setting stay valid.
            if c.credit_bounds != "separate":
                more["bounds"] = c.credit_bounds
            more["ensemble"] = self.members(name)[1]
        elif step == "multihead":
            more["heads"] = c.heads
        elif step == "dapm":
            backbone = self._backbone_step(name)
            more |= {
                "dapm_epochs": c.dapm_epochs,
                "draws": c.dapm_draws,
                "unlabelled": c.dapm_unlabelled,
                "backbone": backbone,
                "backbone_sha256": self.step(name, backbone).sha256,
            }
        return self._common(name, **more)

    def step(self, name, step):
        """Return one finished training step, training it if necessary."""
        job = f"{name}/{step}"
        if job in self.failed:
            raise RuntimeError(f"{job} failed: {self.failed[job]}")
        model = self.specs[name][0]
        if model not in STUDY_NETWORKS:
            make = self._sklearn
        else:
            make = getattr(self, f"_{step.partition('_')[0]}")
        return self.store.step(
            f"{slug(name)}/{step}",
            self._settings(name, step),
            lambda folder: _finite(job, make(name, step, folder)),
        )

    def missing(self):
        """Return the training steps without a finished result, without training."""
        out = []
        for job in self.config.jobs():
            name, step = job.rsplit("/", 1)
            folders = (self.store.folder, *self.store.others)
            path = f"steps/{slug(name)}/{step}/done.json"
            if not any((f / path).is_file() for f in folders):
                out.append(job)
        return out

    def train(self, parts=()):
        """Train the chosen parts, or everything.

        Without parts, a step that fails is noted in ``failed`` and the others go on.
        """
        jobs = self.config.jobs()
        if parts:
            jobs = [job for job in jobs if any(in_part(job, p) for p in parts)]
        for job in jobs:
            try:
                self.step(*job.rsplit("/", 1))
            except (ImportError, StepMismatch):
                raise
            except Exception as e:
                if parts:
                    raise
                logger.exception("%s failed", job)
                self.failed[job] = f"{type(e).__name__}: {e}"

    # ── results ──────────────────────────────────────────────────────────────
    def outputs(self, name, model):
        """Return the outputs of one model by input name, and their checksum."""
        given = self.config.given(name)
        if model in given:
            return self._given(name, model, given[model])
        if model == "ensemble":
            draws, sha = self.members(name)
            return {"draws": draws}, sha
        step = self.step(name, model)
        arrays = step.load()
        if model == "credit":
            arrays = {"credit": arrays}
        if "probabilities" in arrays:
            arrays["scene"] = arrays["probabilities"]
        return arrays, step.sha256

    def members(self, name):
        """Return the member probabilities (members, samples, classes) and checksums."""
        given = self.config.given(name)
        if "ensemble" in given:
            out, sha = self._given(name, "ensemble", given["ensemble"])
            return out["draws"], sha
        steps = [
            self.step(name, f"ensemble_{i + 1}") for i in range(self.config.members)
        ]
        draws = np.stack([s.load()["probabilities"] for s in steps])
        return draws, [s.sha256 for s in steps]

    def _given(self, name, model, source):
        p = read_array(source)
        lead = p.shape[: 0 if model == "baseline" else 1]
        n = len(self.samples)
        shapes = [(*lead, *self.samples.shape, self.classes), (*lead, n, self.classes)]
        if p.shape not in shapes:
            raise ValueError(
                f"Probabilities of {name} ({model}) have shape {p.shape}, "
                f"expected {' or '.join(map(str, shapes))}"
            )
        p = p.reshape(*lead, n, self.classes)
        keys = MODELS[model]
        return dict.fromkeys(keys, p), array_sha256(p)

    # ── training ─────────────────────────────────────────────────────────────
    def _xy(self, subset):
        return self.samples[getattr(self.split, subset)], self.split.y(subset)

    def _fit(self, function, name, **more):
        """Call one training function of clauq.models with the settings of the run."""
        x, y = self._xy("train")
        return function(
            self.specs[name][0],
            x,
            y,
            self._xy("validation"),
            self.classes,
            epochs=self.config.epochs,
            batch_size=self.config.batch_size,
            **more,
        )

    def _keep(self, model, folder):
        model.save(folder / "model.keras")
        _history(model.history_, folder / "history.csv")

    def _predict(self, model, axis=0):
        def predict(x):
            out = model.predict(x, batch_size=512, verbose=0)
            return np.stack(out) if isinstance(out, list | tuple) else out

        return _normalised(self.samples.map(predict, axis))

    def _baseline(self, name, step, folder):
        from ..models.training import train_backbone

        model = self._fit(train_backbone, name, seed=self.config.seed)
        self._keep(model, folder)
        return {"probabilities": self._predict(model)}

    def _ensemble(self, name, step, folder):
        from ..models.training import train_ensemble

        # Member i of train_ensemble has seed + i. One at a time, each is saved at once.
        seed = self.config.seed + int(step.rpartition("_")[2]) - 1
        model = self._fit(train_ensemble, name, members=1, seed=seed)[0]
        self._keep(model, folder)
        return {"probabilities": self._predict(model)}

    def _multihead(self, name, step, folder):
        from ..models.multihead import train_multihead

        c = self.config
        model = self._fit(train_multihead, name, heads=c.heads, seed=c.seed)
        self._keep(model, folder)
        return {"heads": self._predict(model, axis=1)}

    def _credit(self, name, step, folder):
        from ..ensemble import credit_targets
        from ..models.training import credit_predict, train_credit

        c, split = self.config, self.split
        draws, _ = self.members(name)
        model = train_credit(
            self.specs[name][0],
            self.samples[split.train],
            credit_targets(draws[:, split.train]),
            (
                self.samples[split.validation],
                credit_targets(draws[:, split.validation]),
            ),
            self.classes,
            epochs=c.epochs,
            batch_size=c.batch_size,
            seed=c.seed,
            learning_rate=c.credit_learning_rate,
            bounds=c.credit_bounds,
        )
        self._keep(model, folder)
        # Join the outputs in one array, so that every sample is predicted once.
        names = ("p_star", "p_low", "delta_p", "au")
        joined = self.samples.map(
            lambda x: np.concatenate(
                [out[k] for out in [credit_predict(model, x, 512)] for k in names], 1
            )
        )
        k = self.classes
        return dict(zip(names, np.split(joined, (k, 2 * k, 3 * k), axis=1)))

    def _backbone_step(self, name):
        return "ensemble_1" if "baseline" in self.config.given(name) else "baseline"

    def _dapm(self, name, step, folder):
        from ..models import build_model
        from ..models.dapm import DAPM

        c, x = self.config, self.samples[self.split.train]
        free = np.setdiff1d(
            np.arange(len(self.samples)),
            np.concatenate(
                [getattr(self.split, s) for s in ("train", "validation")]
                + [self.split.calibration, self.split.test]
            ),
        )
        rng = np.random.default_rng(c.seed)
        free = rng.permutation(free)[: c.dapm_unlabelled]
        cut = len(free) // 10  # as in the study, a tenth only monitors the training
        weights = self.step(name, self._backbone_step(name)).folder / "model.keras"
        backbone = build_model(
            self.specs[name][0], x.shape[1:], self.classes, weights=str(weights)
        )
        model = DAPM(backbone, self.classes).fit(
            x,
            self.split.y("train"),
            self.samples[free[cut:]],
            validation=self._xy("validation"),
            target_validation=self.samples[free[:cut]] if cut else None,
            stage1_epochs=c.dapm_epochs,
            stage2_epochs=c.dapm_epochs,
            batch_size=c.batch_size,
            seed=c.seed,
            verbose=False,
        )
        model.save(folder, "model")
        for stage, rows in model.history_.items():
            _history(rows, folder / f"history_{stage}.csv")
        seeds = iter(range(c.seed, c.seed + len(self.samples)))
        return {
            "probabilities": _normalised(self.samples.map(model.predict_proba)),
            "draws": _normalised(
                self.samples.map(
                    lambda x: model.sample(x, c.dapm_draws, seed=next(seeds)), axis=1
                )
            ),
        }

    def _sklearn(self, name, step, folder):
        import joblib

        classifier, params = self.specs[name]
        model = sklearn_classifier(classifier)(**params)
        member = int(step.rpartition("_")[2]) if step.startswith("ensemble") else 0
        if "random_state" in model.get_params() and (
            member or "random_state" not in params
        ):
            model.set_params(random_state=self.config.seed + member)
        x, y = self._xy("train")
        model.fit(x.reshape(len(x), -1), y)
        joblib.dump(model, folder / "model.joblib")
        p = self.samples.map(lambda x: model.predict_proba(x.reshape(len(x), -1)))
        return {"probabilities": _normalised(p)}


def _finite(job, arrays):
    """Stop before a network whose training broke down is saved as finished."""
    for key, a in arrays.items():
        if not np.isfinite(a).all():
            raise FloatingPointError(f"{job}: {key} has values that are not finite")
    return arrays


def _normalised(p):
    """Rows that sum to one, also after the change to 32-bit numbers."""
    return p / p.sum(-1, keepdims=True)


def _history(values, path):
    frame = require("pandas").DataFrame(
        values if isinstance(values, list) else dict(values)
    )
    frame.to_csv(path, index=False)

"""Run the whole study pipeline on one scene: train every model with clauq, then every analysis.

Stages: 00 backbone, 01 split CP family, 02 APS/SACP scene maps, 03 ensemble, 04 CREDIT,
05 CreDE, 06 multi-head, 07 Multi-CP, 08 DAPM, 09 DAPM sampling, 10 CP on the DAPM latent,
11 spatial Multi-CP, for AlexNet, GFNet and ViT-UNet. Needs a GPU (about 2.5 h on a T4 for
Indian Pines).

    python tools/run_end_to_end.py indian_pines data/indian_pines runs/e2e

writes ``runs/e2e/result.json`` after every step and checkpoints to ``runs/e2e/checkpoints``.
"""

import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
from replay_dapm import patches
from replay_scene import load_scene

from clauq.benchmark import compare
from clauq.ensemble import credit_targets
from clauq.metrics import classification_report
from clauq.multihead import train_multihead
from clauq.scene import evaluate_scene
from clauq.spatial import predict_scene, spatial_split
from clauq.training import (
    CREDIT_LEARNING_RATE,
    LEARNING_RATE,
    member_probabilities,
    train_backbone,
    train_credit,
    train_ensemble,
)

if len(sys.argv) != 4:
    sys.exit(__doc__)
DS, DATA, RUN = sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
CK = RUN / "checkpoints"
OUT = RUN / "result.json"
KEYS = {"AlexNet": "AlexNet_CNN", "GFNet": "GFNet", "ViT": "ViT_UNet"}
ALPHA = 0.05
t0 = time.time()
result = {"dataset": DS}


def save():
    result["elapsed"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(result, indent=2, default=float))


def step(key, fn):
    s = time.time()
    print(f"\n### {key}", flush=True)
    try:
        result[key] = fn()
    except Exception:  # noqa: BLE001 - record the failure and go on with the next stage
        result[key] = {"error": traceback.format_exc()[-3000:]}
        print(result[key]["error"], flush=True)
    if isinstance(result[key], dict):
        result[key]["seconds"] = round(time.time() - s, 1)
    save()


def tool(*args):
    r = subprocess.run(
        [sys.executable, *map(str, args)],
        check=False,
        cwd=REPO,
        text=True,
        capture_output=True,
    )
    print(r.stdout[-3000:], r.stderr[-3000:], flush=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-2500:])


x, y = load_scene(DS, DATA)
masks = spatial_split(y)
C = int(y.max())
xy = {k: (patches(x, np.argwhere(m)), y[m] - 1) for k, m in masks.items()}
result["pixels"] = {k: int(m.sum()) for k, m in masks.items()}
result["shape"] = list(x.shape)
save()
CK.mkdir(parents=True, exist_ok=True)
test = masks["calibration"] | masks["evaluation"]


def pipeline(name, key):
    xt, yt = xy["train"]
    val = xy["validation"]
    holder = {}

    def s00():
        m = train_backbone(name, xt, yt, val, C, checkpoint=CK / f"{key}_best.keras")
        holder["m"] = m
        pt = m.predict(patches(x, np.argwhere(test)), batch_size=1024, verbose=0)
        return {
            "epochs": len(m.history_["loss"]),
            **classification_report(y[test] - 1, pt),
        }

    step(f"00/{name}", s00)
    if "m" not in holder:
        return

    def s01():
        scene = predict_scene(holder["m"], x)
        holder["scene"] = scene
        cal, ev = masks["calibration"], masks["evaluation"]
        return compare(scene[cal], y[cal] - 1, scene[ev], y[ev] - 1, ALPHA)

    step(f"01/{name}", s01)

    def s02():
        out = {}
        for method in ("aps", "sacp"):
            _, rep = evaluate_scene(
                holder["scene"],
                y,
                masks["calibration"],
                masks["evaluation"],
                alpha=ALPHA,
                method=method,
            )
            out[method] = rep
        return out

    step(f"02/{name}", s02)
    holder.clear()

    def s03():
        members = train_ensemble(name, xt, yt, val, C, folder=CK)
        holder["members"] = members
        p = member_probabilities(members, patches(x, np.argwhere(test)))
        return {
            "members": len(members),
            **classification_report(y[test] - 1, p.mean(0)),
        }

    step(f"03/{name}", s03)

    def s04_train():
        members = holder.pop("members")
        tt = credit_targets(member_probabilities(members, xt))
        tv = credit_targets(member_probabilities(members, val[0]))
        s = train_credit(
            name,
            xt,
            tt,
            (val[0], tv),
            C,
            checkpoint=CK / f"{key}_CREDIT_best.keras",
            learning_rate=CREDIT_LEARNING_RATE.get(DS, LEARNING_RATE),
        )
        return {"epochs": len(s.history_["loss"])}

    if "members" in holder:
        step(f"04train/{name}", s04_train)

    def s06_train():
        m = train_multihead(
            name, xt, yt, val, C, checkpoint=CK / f"{key}_MultiHead_best.keras"
        )
        return {"epochs": len(m.history_["loss"])}

    step(f"06train/{name}", s06_train)

    # analyses on the freshly trained checkpoints
    for stage in ("credit", "crede", "multicp"):

        def run(stage=stage):
            tool(
                "tools/replay_stages.py",
                stage,
                DS,
                name,
                RUN,
                "--data",
                DATA,
                "--checkpoints",
                CK,
            )
            return json.loads((RUN / f"{stage}_{name}.json").read_text())

        label = {"credit": "04", "crede": "05", "multicp": "07+11"}[stage]
        step(f"{label}/{name}", run)

    def s08():
        out = RUN / f"dapm_{name}"
        tool(
            "tools/replay_dapm.py",
            "train",
            DS,
            name,
            out,
            "--data",
            DATA,
            "--weights",
            CK / f"{key}_best.keras",
        )
        return json.loads((out / "metrics.json").read_text())

    step(f"08+09+10/{name}", s08)
    for f in CK.glob(f"{key}_ens_*_final.keras"):
        f.unlink()


for name, key in KEYS.items():
    pipeline(name, key)

result["seconds"] = round(time.time() - t0, 1)
save()
print("done", result["seconds"])

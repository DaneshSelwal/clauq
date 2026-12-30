"""Maps of a classified scene."""

from __future__ import annotations

import numpy as np

from .._optional import require
from ..pipeline.config import slug


def plot_maps(maps, class_names, *, title=""):
    """Draw class maps next to each other and return the matplotlib figure.

    maps goes from a title to an integer array (height, width): 0 to K-1 for the
    classes, -1 (white) for no class and -2 (black) for several classes.
    """
    require("matplotlib")
    from matplotlib.colors import ListedColormap
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    k = len(class_names)
    base = require("matplotlib").colormaps["tab10" if k <= 10 else "tab20"]
    colours = ["black", "white", *(base(i % base.N) for i in range(k))]
    columns = min(4, len(maps))
    rows = -(-len(maps) // columns)
    figure = Figure(figsize=(3.4 * columns, 3.6 * rows + 0.6), layout="constrained")
    axes = np.ravel(figure.subplots(rows, columns, squeeze=False))
    for axis in axes:
        axis.axis("off")
    for axis, (name, values) in zip(axes, maps.items()):
        axis.imshow(
            values + 2,
            cmap=ListedColormap(colours),
            vmin=-0.5,
            vmax=k + 1.5,
            interpolation="nearest",
        )
        axis.set_title(name, fontsize=9)
    names = ["several classes or uncertain", "no class or unlabelled", *class_names]
    figure.legend(
        handles=[
            Patch(facecolor=c, edgecolor="grey", label=n)
            for c, n in zip(colours, names)
        ],
        loc="outside lower center",
        ncols=min(6, k + 2),
        fontsize=8,
    )
    figure.suptitle(title)
    return figure


def save_maps(result, class_names, store) -> list:
    """Write one figure per network and model to ``maps/`` and return the paths."""
    from ..pipeline.evaluate import method_folder

    split, folder = result.split, result.output_dir / "maps"
    folder.mkdir(exist_ok=True)
    shape = split.labels.shape
    truth = np.searchsorted(split.classes, split.labels)
    left_out = split.labels == split.unlabelled
    labels = np.where(left_out, -1, truth.clip(max=len(class_names) - 1))
    good = result.metrics[result.metrics["status"] == "ok"]
    paths = []
    for (network, model), rows in good.groupby(["network", "model"], sort=False):
        maps = {"Labels": labels}
        for method in rows["method"]:
            arrays = store.finished[method_folder(network, model, method)].load()
            predicted = arrays["prediction"].astype(int)
            maps.setdefault("Prediction", predicted.reshape(shape))
            if "sets" in arrays:
                size = arrays["sets"].sum(1)
                values = np.where(size == 1, arrays["sets"].argmax(1), -1)
                values = np.where(size > 1, -2, values)
            elif "measure_uncertain" in arrays:
                flagged = arrays["measure_uncertain"].astype(bool)
                values = np.where(flagged, -2, predicted)
            else:
                continue
            maps[str(method)] = values.reshape(shape)
        paths.append(folder / f"{slug(network)}_{model}.png")
        plot_maps(maps, class_names, title=f"{network}, {model}").savefig(
            paths[-1], dpi=150
        )
    return paths

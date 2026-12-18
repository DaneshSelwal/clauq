"""Fetch pinned GFNet inputs for the scheduled DIAS and 6-Band replay."""

import argparse
import hashlib
import subprocess
import zipfile
from pathlib import Path

HF = "https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification/resolve/b867e87afa2c645af76cd524ef7ce7fc67c59712/examples"
SOURCES = {
    "dias": (
        "dias-dataset-k01",
        "",
        {
            "k001.mat": "bd04d31e1659bc2511d90d82dc51db691c8ffe18aa1d1d057d07e5ec13541b0d",
            "k002.mat": "83c167005e7bf05d474fe13849f1e88a338fb5725318693ef60e7003978acd1e",
            "GFNet_best.keras": "84af03b50057e32fad76d855efa86ba378926130108e03d20eeb4bbcf282ea01",
        },
    ),
    "6_band": (
        "dias-6-bands-data",
        "baseline/models/",
        {
            "ref.csv": "8389087ad918bb2ac4b70d4c5579dd5a2970871cc69d00f068f84a12217ca56d",
            "data.csv": "e5a73d42824a9af1e9d7a7139f3e838a4c3cbe5d45ef1cf84279dc95a3d84eef",
            "GFNet_best.keras": "8c4b868805c7df07b13d80e0c7fdd1611e3e1d8543c8eb951c9d1db395dab46b",
        },
    ),
}


def fetch(dataset, folder):
    slug, prefix, hashes = SOURCES[dataset]
    folder.mkdir(parents=True, exist_ok=False)

    def download(url, name):
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--max-time",
                "240",
                url,
                "-o",
                str(folder / name),
            ],
            check=True,
        )

    download(
        f"https://www.kaggle.com/api/v1/datasets/download/daneshselwal/{slug}",
        "input.zip",
    )
    with zipfile.ZipFile(folder / "input.zip") as z:
        for name in hashes:
            if name.endswith(".keras"):
                download(
                    f"{HF}/{dataset}_uncertainty_quantification/results/models/{prefix}{name}",
                    name,
                )
            else:
                (folder / name).write_bytes(z.read(name))
            if hashlib.sha256((folder / name).read_bytes()).hexdigest() != hashes[name]:
                raise ValueError(f"Checksum mismatch for {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=list(SOURCES))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    fetch(args.dataset, args.folder)

"""Repeat one comparison group with 0.2.0 and with the new code, to measure run-to-run noise.

    python tools/parity/repeat.py training OLD_PATH OUTPUT_DIR [--repeats 5]

OLD_PATH is a folder that holds clauq 0.2.0. Old and new runs alternate, each in its own
process. The Markdown report compares every pair within and between the versions.
"""

import argparse
import itertools
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

CASES = Path(__file__).with_name("cases.py")


def run(group, folder, version, extra_path=None):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    if extra_path is not None:
        env["PYTHONPATH"] = str(extra_path)
    subprocess.run(
        [
            sys.executable,
            "-W",
            "ignore::DeprecationWarning",
            str(CASES),
            group,
            str(folder),
            version,
        ],
        check=True,
        env=env,
        stdout=subprocess.DEVNULL,
    )
    with np.load(folder / f"{group}.npz") as data:
        return dict(data)


def compare(a, b):
    """Return the names of the arrays that differ and the largest gap."""
    if a.keys() != b.keys():
        raise ValueError("The runs hold different arrays")
    names, gap = set(), 0.0
    for k, x in a.items():
        if np.array_equal(x, b[k]):
            continue
        names.add(k)
        if x.dtype.kind in "fiu" and x.shape == b[k].shape:
            gap = max(gap, float(np.abs(x.astype(float) - b[k].astype(float)).max()))
        else:
            gap = float("inf")
    return names, gap


def cpu():
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        return platform.processor()
    return re.search(r"model name\s*: (.+)", text)[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group")
    parser.add_argument("old_path", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    import clauq

    old, new = [], []
    for i in range(args.repeats):
        old.append(run(args.group, args.output / f"old{i}", "0.2.0", args.old_path))
        new.append(run(args.group, args.output / f"new{i}", clauq.__version__))
        print(f"repeat {i + 1} done", file=sys.stderr, flush=True)

    threads = os.environ.get("TF_NUM_INTRAOP_THREADS", "default")
    print(f"## {args.group}: {args.repeats} runs of each version\n")
    print(f"CPU: {cpu()}, {os.cpu_count()} cores, TensorFlow threads: {threads}\n")
    print("| Pairs | identical | largest gap | arrays that ever differ |")
    print("|---|---:|---:|---|")
    groups = {
        "0.2.0 with 0.2.0": list(itertools.combinations(old, 2)),
        "new with new": list(itertools.combinations(new, 2)),
        "0.2.0 with new": list(itertools.product(old, new)),
    }
    for label, pairs in groups.items():
        results = [compare(a, b) for a, b in pairs]
        same = sum(not names for names, _ in results)
        gap = max(g for _, g in results)
        names = sorted(set().union(*(n for n, _ in results)))
        print(
            f"| {label} | {same} of {len(pairs)} | {gap:.3g} | {', '.join(names) or '-'} |"
        )
    # Runs that gave exactly the same numbers share a letter.
    seen, letters = [], []
    for r in itertools.chain(*zip(old, new)):
        for i, s in enumerate(seen):
            if not compare(r, s)[0]:
                break
        else:
            i = len(seen)
            seen.append(r)
        letters.append(chr(65 + i))
    print(f"\nDistinct results, 0.2.0 runs: {' '.join(letters[::2])}")
    print(f"\nDistinct results, new runs: {' '.join(letters[1::2])}\n")


if __name__ == "__main__":
    main()

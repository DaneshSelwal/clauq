"""Package a wheel and regression tests into a private, offline Kaggle script."""

import argparse
import base64
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

RUNNER = """
import base64, hashlib, os, subprocess, sys, tempfile, time
from pathlib import Path

start=time.monotonic()
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"]="1"
with tempfile.TemporaryDirectory() as work:
    root=Path(work)
    for name,encoded in files.items():
        (root/name).write_bytes(base64.b64decode(encoded))
    wheel=next(root.glob("*.whl"))
    assert hashlib.sha256(wheel.read_bytes()).hexdigest()==digest
    target=root/"site"
    subprocess.run([sys.executable,"-m","pip","install","--no-index","--no-deps","--target",str(target),str(wheel)],check=True)
    os.environ["PYTHONPATH"]=str(target)
    os.environ["PATH"]=str(target/"bin")+os.pathsep+os.environ["PATH"]
    subprocess.run([sys.executable,str(root/"smoke.py")],check=True)
    subprocess.run([sys.executable,"-m","pytest","-q",str(root),"--junitxml=tests.xml"],check=True)
    Path("verified.txt").write_text(f"Revision {revision}\\nWheel SHA256 {digest}\\nSeconds {time.monotonic()-start:.2f}\\n")
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("owner")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    (wheel,) = list((ROOT / "dist").glob("clauq-*.whl"))
    paths = [
        wheel,
        ROOT / "tools/kaggle/smoke.py",
        *sorted((ROOT / "tests").glob("test_*.py")),
    ]
    files = {p.name: base64.b64encode(p.read_bytes()).decode() for p in paths}
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    (args.output / "run.py").write_text(
        f"files={files!r}\ndigest={digest!r}\nrevision={revision!r}\n" + RUNNER
    )
    metadata = {
        "id": f"{args.owner}/clauq-cpu-smoke",
        "title": "Clauq CPU Smoke",
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (args.output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()

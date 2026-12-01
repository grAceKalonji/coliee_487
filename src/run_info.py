"""Write runs/run_info.json: what produced the results in runs/.

Records the library versions, Python, GPU and CUDA, the git commit of the code, and every result
file under runs/ with its size, last-modified time and SHA-256 (big caches are listed without a
hash). Run it on the machine that made the results, with the same venv, after a run finishes:

    python -m src.run_info

The versions that matter (transformers, peft, datasets) are pinned in requirements-gpu.txt, so a
snapshot taken after the runs, in the same venv, records the versions the runs used.
"""
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

RUNS = Path("runs")
OUT = RUNS / "run_info.json"
PACKAGES = ["torch", "transformers", "peft", "datasets", "bitsandbytes", "accelerate", "lightgbm",
            "scikit-learn", "xgboost", "numpy", "pandas", "scipy", "sentence-transformers", "spacy",
            "rank-bm25", "nltk"]
HASH_LIMIT = 200 * 1024 * 1024          # files above 200 MB are listed without a hash


def versions():
    out = {}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def gpu():
    try:
        import torch
    except ImportError:
        return {"torch": None}
    info = {"cuda_available": torch.cuda.is_available(), "cuda_build": torch.version.cuda}
    if torch.cuda.is_available():
        info["device"] = torch.cuda.get_device_name(0)
        info["memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 1)
    return info


def git():
    def run(*args):
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    status = run("status", "--porcelain")
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "uncommitted_changes": None if status is None else bool(status)}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def result_files(root=RUNS):
    files = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p == OUT:
            continue
        st = p.stat()
        files.append({"path": str(p), "bytes": st.st_size,
                      "modified": datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(timespec="seconds"),
                      "sha256": sha256(p) if st.st_size <= HASH_LIMIT else None})
    return files


def collect(root=RUNS):
    return {"written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "host": socket.gethostname(),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "packages": versions(),
            "gpu": gpu(),
            "git": git(),
            "env": {k: os.environ.get(k) for k in ("HF_HOME", "COLIEE_TASK2")},
            "files": result_files(root)}


def main():
    info = collect()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(info, indent=2))
    print(f"host {info['host']}, python {info['python']}, commit {info['git']['commit']}")
    print("packages: " + ", ".join(f"{k} {v}" for k, v in info["packages"].items() if v))
    print(f"gpu: {info['gpu']}")
    print(f"{len(info['files'])} result files recorded. Saved {OUT}")


if __name__ == "__main__":
    main()

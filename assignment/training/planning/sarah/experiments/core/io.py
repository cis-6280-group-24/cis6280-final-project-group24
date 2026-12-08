"""Versioned, atomic local artifacts; NumPy archives never contain pickled objects."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np

SCHEMA = "stack-diagnostics-v1"
ROOT = Path(__file__).resolve().parents[6]


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    os.replace(temp, path)


def write_npz(path, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temp, path)


def load_state(path):
    with np.load(path, allow_pickle=False) as f:
        data = {key: f[key] for key in f.files}
    meta = json.loads(str(data.pop("metadata")))
    if meta["schema"] != SCHEMA:
        raise ValueError("Unsupported state schema")
    return data, meta


def identity(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=digest(path))


def provenance():
    import importlib.metadata
    import subprocess
    sources = list((ROOT/"cube_pick").glob("*.py"))
    sources += list((ROOT/"assignment/training").rglob("*.py"))
    sources += list((ROOT/"assets").glob("*.json"))
    sources += list((ROOT/"assets/sharpa").rglob("*"))
    sources = sorted(p for p in sources if p.is_file() and "__pycache__" not in p.parts)
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in sources}
    versions = {}
    for package in ("numpy", "torch", "mujoco"):
        versions[package] = importlib.metadata.version(package)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                            text=True, capture_output=True).stdout.strip()
    return dict(source_hashes=hashes, versions=versions, git_commit=commit)


def local_artifact(path):
    """Resolve archived model/data locations without rewriting original metadata."""
    path=Path(path)
    if path.exists():return path
    for marker in ('checkpoints','dataset'):
        if marker in path.parts:
            return ROOT.joinpath(*path.parts[path.parts.index(marker):])
    return path

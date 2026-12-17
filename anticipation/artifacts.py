"""Small, atomic artifact helpers shared by the experiment commands."""

import hashlib
import json
import os
import tempfile
from pathlib import Path


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_seed(*parts):
    """A seed independent of Python's process-randomised hash()."""
    value = json.dumps(parts, sort_keys=True, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "little")


def atomic_text(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(content)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def atomic_torch_save(path, value):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=".pt")
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(value, stream)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def ground_truth_digest(dataset, videos):
    digest = hashlib.sha256()
    for video in sorted(set(videos)):
        digest.update(video.encode())
        digest.update(file_digest(dataset.root / "groundTruth" / f"{video}.txt").encode())
    return digest.hexdigest()


def require_matching(saved, expected, context):
    differences = {key: (saved.get(key), value) for key, value in expected.items()
                   if saved.get(key) != value}
    if differences:
        raise ValueError(f"{context}: incompatible existing artifact {differences}; use a separate output directory")


def source_digest(spec, videos):
    """Content fingerprint of the observation inputs used by a run."""
    if spec == "gt":
        return None
    if spec.startswith("smooth:"):
        _, _, underlying = spec.split(":", 2)
        return source_digest(underlying, videos)
    kind, directory = spec.split(":", 1)
    root = Path(directory)
    if kind == "corrupt":
        return file_digest(root)
    if kind == "prefix":
        paths = sorted(p for v in videos for p in root.glob(f"obs*/{v}.txt"))
    else:
        paths = [root / f"{v}.{'npz' if kind == 'cuts' else 'txt'}" for v in sorted(videos)]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(root)).encode())
        digest.update(file_digest(path).encode())
    return digest.hexdigest()

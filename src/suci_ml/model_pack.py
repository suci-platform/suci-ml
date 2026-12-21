# Copyright (c) 2026 Ashutosh Sinha. All rights reserved. Sūci ML. Proprietary: see LICENSE.
"""models.lock: what model files this release may run, and the check that the files on disk are exactly those."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from suci_ml.gliner_engine import sha256_file

DEFAULT_LOCK = Path(__file__).resolve().parents[2] / "models" / "models.lock"


class ModelIntegrityError(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelPack:
    name: str
    directory: Path
    model_sha256: str
    tokenizer_sha256: str
    lock_sha256: str
    kind: str


def verify(models_dir: Path, lock_path: Path = DEFAULT_LOCK, name: str | None = None) -> ModelPack:
    """Hash every file listed in the lock; raise ModelIntegrityError on any missing file or mismatch."""
    lock_bytes = lock_path.read_bytes()
    lock = json.loads(lock_bytes)
    name = name or lock["default"]
    entry = lock["models"].get(name)
    if entry is None:
        raise ModelIntegrityError(f"model {name!r} is not in {lock_path}")
    directory = models_dir / name
    for fname, meta in sorted(entry["files"].items()):
        path = directory / fname
        if not path.is_file():
            raise ModelIntegrityError(f"{path} is missing")
        actual = sha256_file(path)
        if actual != meta["sha256"]:
            raise ModelIntegrityError(f"{path}: sha256 {actual} does not match models.lock {meta['sha256']}")
    return ModelPack(
        name=name,
        directory=directory,
        model_sha256=entry["files"]["model.onnx"]["sha256"],
        tokenizer_sha256=entry["files"]["tokenizer.json"]["sha256"],
        lock_sha256=hashlib.sha256(lock_bytes).hexdigest(),
        kind=entry["kind"],
    )

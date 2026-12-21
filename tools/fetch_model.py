# Copyright (c) 2026 Ashutosh Sinha. All rights reserved. Sūci ML. Proprietary: see LICENSE.
"""Download a model whose publisher ships ONNX, at the revision and with the hashes models.lock pins (needs a network; never run by a worker).

    uv run --no-sync python tools/fetch_model.py --name multilingual-e5-small --models-dir $HOME/suci-bench-scratch/models

A file whose hash differs from the lock is deleted and the run fails.
"""
import argparse
import json
import shutil
import sys
import urllib.request
from pathlib import Path

from suci_ml.gliner_engine import sha256_file
from suci_ml.model_pack import DEFAULT_LOCK

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--models-dir", type=Path, required=True)
ap.add_argument("--folder", default="onnx", help="the folder of the repository that holds the files")
ap.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
a = ap.parse_args()

entry = json.loads(a.lock.read_text())["models"][a.name]
out = a.models_dir / a.name
out.mkdir(parents=True, exist_ok=True)
for name, meta in sorted(entry["files"].items()):
    path = out / name
    if path.is_file() and sha256_file(path) == meta["sha256"]:
        print("have", path)
        continue
    part = out / (name + ".part")
    with urllib.request.urlopen(f"{entry['source']}/resolve/{entry['revision']}/{a.folder}/{name}") as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    actual = sha256_file(part)
    if actual != meta["sha256"]:
        part.unlink()
        sys.exit(f"{name}: sha256 {actual} does not match models.lock {meta['sha256']}")
    part.rename(path)
    print("fetched", path)

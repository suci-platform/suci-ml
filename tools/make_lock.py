# Copyright (c) 2026 Ashutosh Sinha. All rights reserved. Sūci ML. Proprietary: see LICENSE.
"""Record a model's files (sha256, size), source, revision and licence in models/models.lock.

    uv run --no-sync python tools/make_lock.py --name gliner_medium-v2.1 --models-dir $HOME/suci-bench-scratch/models \\
        --source urchade/gliner_medium-v2.1 --revision <sha> --licence Apache-2.0 --licence-url <url> --licence-line "license: apache-2.0"

A model whose publisher ships ONNX needs no export: give --kind, --files and --format, and leave --exported-with out.
"""
import argparse
import json
from pathlib import Path

from suci_ml.gliner_engine import sha256_file

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--models-dir", type=Path, required=True)
ap.add_argument("--source", required=True)
ap.add_argument("--revision", required=True)
ap.add_argument("--licence", required=True)
ap.add_argument("--licence-url", required=True)
ap.add_argument("--licence-line", required=True)
ap.add_argument("--lock", type=Path, default=Path(__file__).resolve().parents[1] / "models/models.lock")
ap.add_argument("--exported-with", default="")
ap.add_argument("--kind", default="gliner-span-uniencoder")
ap.add_argument("--format", default="onnx (exported once offline with tools/export_gliner.py; no pickled objects at run time)")
ap.add_argument("--files", nargs="+", default=["model.onnx", "tokenizer.json", "gliner_config.json"])
ap.add_argument("--default", action="store_true")
a = ap.parse_args()

lock = json.loads(a.lock.read_text()) if a.lock.exists() else {"lock_version": 1, "default": a.name, "models": {}}
d = a.models_dir / a.name
files = {f: {"sha256": sha256_file(d / f), "size": (d / f).stat().st_size} for f in a.files}
lock["models"][a.name] = {
    "kind": a.kind,
    "source": f"https://huggingface.co/{a.source}",
    "revision": a.revision,
    "licence": a.licence,
    "licence_evidence": {"url": a.licence_url, "line": a.licence_line},
    "format": a.format,
    "exported_with": a.exported_with,
    "files": files,
}
if a.default:
    lock["default"] = a.name
a.lock.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")
print(a.lock)

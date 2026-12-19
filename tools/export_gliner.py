# Copyright (c) 2026 Ashutosh Sinha. All rights reserved. Sūci ML. Proprietary: see LICENSE.
"""One-time, offline export of a GLiNER v2.1 model to ONNX (dev only; needs the `export` extra: torch CPU + gliner).

    uv run --extra export python tools/export_gliner.py --repo urchade/gliner_medium-v2.1 --revision <sha> --out $HOME/suci-bench-scratch/models/gliner_medium-v2.1

Writes model.onnx, tokenizer.json and gliner_config.json into --out. Then run tools/make_lock.py to record the hashes in models/models.lock.
"""
import argparse
import os
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="urchade/gliner_medium-v2.1")
    ap.add_argument("--revision", required=True, help="the exact Hugging Face commit to export")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--opset", type=int, default=19)
    a = ap.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    import torch
    from gliner import GLiNER
    from huggingface_hub import snapshot_download

    torch.set_num_threads(4)
    src = Path(snapshot_download(a.repo, revision=a.revision))
    model = GLiNER.from_pretrained(str(src), load_tokenizer=True)
    a.out.mkdir(parents=True, exist_ok=True)
    model.export_to_onnx(a.out, onnx_filename="model.onnx", quantize=False, opset=a.opset)
    tok = model.data_processor.transformer_tokenizer
    tok.save_pretrained(a.out / "_tok")
    shutil.copy(a.out / "_tok" / "tokenizer.json", a.out / "tokenizer.json")
    shutil.rmtree(a.out / "_tok")
    shutil.copy(src / "gliner_config.json", a.out / "gliner_config.json")
    for p in sorted(a.out.iterdir()):
        print(p, p.stat().st_size)


if __name__ == "__main__":
    main()

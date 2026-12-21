# Copyright (c) 2026 Ashutosh Sinha. All rights reserved. Sūci ML. Proprietary: see LICENSE.
"""multilingual-e5-small on ONNX Runtime and numpy: one text in, one unit vector of 384 half-precision numbers out.

As the publisher's model card says: the text gets the prefix "query: " or "passage: ", at most 512 tokens are read, the last hidden states are
averaged over the tokens, and the average is scaled to unit length. For repeatability each text is run on its own, never padded into a batch
(padding changes the last bits, so a vector would depend on its neighbours), and the result is rounded to 16-bit floats, which is how it is
stored. A vector is still only the same on the same model, runtime and kind of CPU; the caller keeps the runtime facts with it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from suci_ml.gliner_engine import session_options

KIND = "e5-text-encoder"
POOLING_VERSION = "e5-mean-fp16/1"
MAX_TOKENS = 512
PREFIXES = {"QUERY": "query: ", "PASSAGE": "passage: "}


def cpu_isa(cpuinfo: Path = Path("/proc/cpuinfo")) -> str:
    """The vector instructions ONNX Runtime may choose its kernels by, sorted; empty where the system does not say."""
    try:
        lines = cpuinfo.read_text().splitlines()
    except OSError:
        return ""
    flags = next((ln.split(":", 1)[1].split() for ln in lines if ln.lower().startswith(("flags", "features"))), [])
    return ",".join(sorted({f for f in flags if f.startswith(("avx", "amx", "fma", "f16c", "asimd", "sve", "bf16", "i8mm"))}))


class EmbedEngine:
    def __init__(self, model_dir: Path, intra_op_threads: int = 1):
        self.dimension: int = int(json.loads((model_dir / "config.json").read_text())["hidden_size"])
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(MAX_TOKENS)
        self.intra_op_threads = intra_op_threads
        self.session = ort.InferenceSession(
            str(model_dir / "model.onnx"), session_options(intra_op_threads), providers=["CPUExecutionProvider"]
        )
        self.onnxruntime_version = ort.__version__

    def embed(self, text: str) -> tuple[np.ndarray, bool]:
        """The vector of a text that already has its prefix, and whether the text was longer than the model reads."""
        enc = self.tokenizer.encode(text)
        ids = np.asarray([enc.ids], dtype=np.int64)
        hidden = self.session.run(
            ["last_hidden_state"],
            {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)},
        )[0][0]
        mean = hidden.astype(np.float64).mean(axis=0)
        return (mean / np.linalg.norm(mean)).astype(np.float16), bool(enc.overflowing)

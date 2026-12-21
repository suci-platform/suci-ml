# Copyright (c) 2026 Ashutosh Sinha. All rights reserved. Sūci ML. Proprietary: see LICENSE.
"""GLiNER (span model, v2.1) on ONNX Runtime and numpy. No torch at run time.

A faithful port of the pieces of the `gliner` package that matter for the uni-encoder span model:
  * word splitting      gliner.data_processing.tokenizer.WhitespaceTokenSplitter   (regex `\\w+(?:[-_]\\w+)*|\\S`)
  * prompt building     gliner.data_processing.processor.UniEncoderSpanProcessor   (`<<ENT>> label ... <<SEP>> words`)
  * word mask           gliner.data_processing.utils.prepare_word_mask              (first sub-token of each word)
  * span enumeration    gliner.data_processing.utils.prepare_span_idx               (start-major, width 0..max_width-1)
  * decoding            gliner.decoding.decoder.SpanDecoder + greedy_search         (flat NER, optional multi-label)

Differences, on purpose, for repeatability (design note section 5): scores are rounded to 1e-4 BEFORE the threshold is applied, the greedy
search sees the rounded scores, and the output is ordered by (start, end, label). All offsets are Unicode code points (Python str indices).
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

DECODER_VERSION = "gliner-span-np/1"
GRAPH_OPTIMIZATION = "ORT_ENABLE_EXTENDED"
ENT_TOKEN = "<<ENT>>"
SEP_TOKEN = "<<SEP>>"
SCORE_DECIMALS = 4
_WORD = re.compile(r"\w+(?:[-_]\w+)*|\S")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def labels_sha256(labels: list[str]) -> str:
    return hashlib.sha256("\n".join(labels).encode("utf-8")).hexdigest()


def split_words(text: str) -> list[tuple[str, int, int]]:
    """(word, start, end) with code-point offsets, end exclusive."""
    return [(m.group(), m.start(), m.end()) for m in _WORD.finditer(text)]


def session_options(intra_op_threads: int) -> ort.SessionOptions:
    """The settings every engine here runs under, chosen for repeatable answers."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = intra_op_threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    so.use_deterministic_compute = True
    so.enable_mem_pattern = False
    so.log_severity_level = 3
    return so


@dataclass(frozen=True)
class Entity:
    start: int
    end: int
    label: str
    score: float
    text: str


class GlinerEngine:
    def __init__(self, model_dir: Path, intra_op_threads: int = 1):
        cfg = json.loads((model_dir / "gliner_config.json").read_text())
        self.max_width: int = int(cfg["max_width"])
        self.max_len: int = int(cfg["max_len"])
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.intra_op_threads = intra_op_threads
        self.session = ort.InferenceSession(str(model_dir / "model.onnx"), session_options(intra_op_threads), providers=["CPUExecutionProvider"])
        self.onnxruntime_version = ort.__version__

    # -- one passage ------------------------------------------------------------------------------------------------------------
    def entities(self, text: str, labels: list[str], threshold: float = 0.5, multi_label: bool = False) -> list[Entity]:
        words = split_words(text)[: self.max_len]
        labels = list(dict.fromkeys(labels))  # duplicates removed, first occurrence kept (gliner make_mapping)
        if not words or not labels:
            return []
        n = len(words)
        prompt: list[str] = []
        for lab in labels:
            prompt.append(ENT_TOKEN)
            if lab:
                prompt.append(lab)
        prompt.append(SEP_TOKEN)
        enc = self.tokenizer.encode(prompt + [w for w, _, _ in words], is_pretokenized=True)
        ids = np.asarray([enc.ids], dtype=np.int64)
        words_mask = np.zeros((1, len(enc.ids)), dtype=np.int64)
        prev = None
        for i, wid in enumerate(enc.word_ids):
            if wid is not None and wid != prev and wid >= len(prompt):
                words_mask[0, i] = wid - len(prompt) + 1
            prev = wid
        k = self.max_width
        starts = np.repeat(np.arange(n, dtype=np.int64), k)
        span_idx = np.stack([starts, starts + np.tile(np.arange(k, dtype=np.int64), n)], axis=1)[None]
        span_mask = (span_idx[0, :, 1] <= n - 1)[None]
        logits = self.session.run(
            ["logits"],
            {
                "input_ids": ids,
                "attention_mask": np.ones_like(ids),
                "words_mask": words_mask,
                "text_lengths": np.asarray([[n]], dtype=np.int64),
                "span_idx": span_idx,
                "span_mask": span_mask,
            },
        )[0]
        probs = 1.0 / (1.0 + np.exp(-logits[0].astype(np.float64)))  # (L, K, C)
        probs = np.round(probs[:n, :, : len(labels)], SCORE_DECIMALS)
        s_idx, k_idx, c_idx = np.nonzero(probs > threshold)  # row-major: start, width, class (same order as torch.where)
        keep = (s_idx + k_idx + 1) <= n
        cands = [(int(s), int(s + k), int(c), float(probs[s, k, c])) for s, k, c in zip(s_idx[keep], k_idx[keep], c_idx[keep])]
        chosen = _greedy(cands, multi_label)
        out = [
            Entity(words[s][1], words[e][2], labels[c], score, text[words[s][1] : words[e][2]])
            for s, e, c, score in chosen
        ]
        out.sort(key=lambda x: (x.start, x.end, x.label))
        return out


def _greedy(cands: list[tuple[int, int, int, float]], multi_label: bool) -> list[tuple[int, int, int, float]]:
    """gliner BaseDecoder.greedy_search with flat_ner=True: best score first, drop anything overlapping a kept span."""
    kept: list[tuple[int, int, int, float]] = []
    for s, e, c, score in sorted(cands, key=lambda x: -x[3]):  # stable: ties keep (start, width, class) order
        clash = False
        for ks, ke, kc, _ in kept:
            if (s, e) == (ks, ke):
                if not multi_label:
                    clash = True
                    break
            elif not (s > ke or ks > e):
                clash = True
                break
        if not clash:
            kept.append((s, e, c, score))
    return kept

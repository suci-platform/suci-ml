# Copyright (c) 2026 Ashutosh Sinha. All rights reserved. Sūci ML. Proprietary: see LICENSE.
"""Throughput of the Tier 2 engine: windows/s and documents/s with N single-threaded processes.

    nice -n 10 uv run --no-sync python tools/bench.py --models-dir $HOME/suci-bench-scratch/models --processes 1 4 8
A window is a passage of about --words words (384 is the largest the Java chunker sends); a document is --windows-per-doc windows.
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from sentences import LABELS, SENTENCES  # noqa: E402

from suci_ml.gliner_engine import GlinerEngine, split_words  # noqa: E402


def windows(words: int, count: int) -> list[str]:
    pool = [s for s in SENTENCES if s.strip()]
    out = []
    for i in range(count):
        text, j = "", i
        while len(split_words(text)) < words:
            text += pool[j % len(pool)] + " "
            j += 1
        out.append(text)
    return out


def child(model_dir, wins, q, go):
    e = GlinerEngine(Path(model_dir), 1)
    e.entities(wins[0], LABELS)
    q.put("ready")
    go.wait()
    t = time.perf_counter()
    for w in wins:
        e.entities(w, LABELS)
    q.put(time.perf_counter() - t)


def run(model_dir, n, words, per_proc):
    ctx = mp.get_context("spawn")
    wins = windows(words, per_proc)
    qs = [ctx.Queue() for _ in range(n)]
    go = ctx.Event()
    ps = [ctx.Process(target=child, args=(model_dir, wins, q, go)) for q in qs]
    for p in ps:
        p.start()
    for q in qs:
        assert q.get() == "ready"
    t0 = time.perf_counter()
    go.set()
    for q in qs:
        q.get()
    wall = time.perf_counter() - t0
    for p in ps:
        p.join()
    return n * per_proc / wall


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--model", default="gliner_medium-v2.1")
    ap.add_argument("--processes", type=int, nargs="+", default=[1])
    ap.add_argument("--words", type=int, nargs="+", default=[60, 200, 380])
    ap.add_argument("--per-proc", type=int, default=6)
    a = ap.parse_args()
    res = {}
    for w in a.words:
        for n in a.processes:
            res[f"{w}words_{n}proc"] = round(run(str(Path(a.models_dir) / a.model), n, w, a.per_proc), 2)
            print(w, "words,", n, "processes:", res[f"{w}words_{n}proc"], "windows/s", flush=True)
    print(json.dumps(res))

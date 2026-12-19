# Copyright (c) 2026 Ashutosh Sinha. All rights reserved. Sūci ML. Proprietary: see LICENSE.
"""The Tier 2 worker: gRPC `Extract.Entities` and `Extract.Info` over GLiNER on ONNX Runtime (CPU, single-threaded by default).

    suci-ml-worker --models-dir $HOME/suci-bench-scratch/models --port 50061 --processes 4

Parallelism is separate processes. With --processes N a small supervisor starts N single-threaded children that all listen on the same port
(SO_REUSEPORT; the kernel spreads new connections across them) and restarts any child that dies. Clients should therefore open several
connections (a channel pool of at least N). Each process holds its own copy of the model (about 1 GB of memory each).
Each child refuses to start if any model file differs from models/models.lock.
"""
from __future__ import annotations

import argparse
import signal
import subprocess
import sys
import threading
import time
from concurrent import futures
from pathlib import Path

import grpc

from suci_ml._gen import ml_pb2, ml_pb2_grpc
from suci_ml.gliner_engine import DECODER_VERSION, GRAPH_OPTIMIZATION, GlinerEngine, labels_sha256
from suci_ml.model_pack import DEFAULT_LOCK, ModelIntegrityError, ModelPack, verify

DEFAULT_THRESHOLD = 0.5  # used when the request's threshold is 0 (proto3 cannot tell "unset" from 0)


class ExtractService(ml_pb2_grpc.ExtractServicer):
    def __init__(self, pack: ModelPack, engine: GlinerEngine):
        self.pack = pack
        self.engine = engine

    def _runtime(self, labels: list[str]) -> ml_pb2.RuntimeFacts:
        return ml_pb2.RuntimeFacts(
            model_id=self.pack.name,
            model_sha256=self.pack.model_sha256,
            tokenizer_sha256=self.pack.tokenizer_sha256,
            onnxruntime_version=self.engine.onnxruntime_version,
            intra_op_threads=self.engine.intra_op_threads,
            inter_op_threads=1,
            decoder_version=DECODER_VERSION,
            labels_sha256=labels_sha256(labels),
            graph_optimization=GRAPH_OPTIMIZATION,
        )

    def Info(self, request, context):
        return ml_pb2.InfoResponse(
            runtime=self._runtime([]), max_tokens=self.engine.max_len, models_lock_sha256=self.pack.lock_sha256
        )

    def Entities(self, request, context):
        if request.model_sha256 and request.model_sha256 != self.pack.model_sha256:
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                f"model_sha256 mismatch: request pins {request.model_sha256}, worker runs {self.pack.model_sha256}",
            )
        labels = list(request.labels)
        threshold = request.threshold or DEFAULT_THRESHOLD
        if not 0.0 < threshold < 1.0:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "threshold must be in (0, 1)")

        def run(text: str):
            return [
                ml_pb2.Entity(start=e.start, end=e.end, label=e.label, score=e.score, text=e.text)
                for e in self.engine.entities(text, labels, threshold, request.multi_label)
            ]

        resp = ml_pb2.EntitiesResponse(model=self.pack.name, runtime=self._runtime(labels))
        if request.passages:
            for p in request.passages:
                resp.results.add(id=p.id, entities=run(p.text))
        else:
            resp.entities.extend(run(request.text))
        return resp


def build_server(pack: ModelPack, engine: GlinerEngine, address: str) -> tuple[grpc.Server, int]:
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=1),  # one passage at a time per process; parallelism is processes
        options=[("grpc.so_reuseport", 1), ("grpc.max_receive_message_length", 64 << 20), ("grpc.max_send_message_length", 64 << 20)],
        maximum_concurrent_rpcs=64,
    )
    ml_pb2_grpc.add_ExtractServicer_to_server(ExtractService(pack, engine), server)
    port = server.add_insecure_port(address)
    if port == 0:
        raise RuntimeError(f"cannot bind {address}")
    return server, port


def serve_one(args) -> int:
    try:
        pack = verify(Path(args.models_dir), Path(args.lock), args.model)
    except ModelIntegrityError as e:
        print(f"REFUSED: {e}", file=sys.stderr, flush=True)
        return 3
    engine = GlinerEngine(pack.directory, args.intra_op)
    server, port = build_server(pack, engine, f"{args.host}:{args.port}")
    server.start()
    print(f"READY {port}", flush=True)
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    stop.wait()
    server.stop(2).wait()
    return 0


def supervise(args) -> int:
    """Start N children, restart any that die, stop them all on SIGTERM/SIGINT."""
    cmd = [sys.executable, "-m", "suci_ml.worker", "--processes", "1"] + _passthrough(args)
    stopping = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stopping.set())
    children: list[subprocess.Popen] = [subprocess.Popen(cmd, stdout=subprocess.DEVNULL) for _ in range(args.processes)]
    print(f"SUPERVISOR started {args.processes} workers on port {args.port}", flush=True)
    code = 0
    while not stopping.is_set():
        for i, c in enumerate(children):
            rc = c.poll()
            if rc is not None:
                if rc == 3:  # integrity refusal: restarting cannot help
                    code = 3
                    stopping.set()
                    break
                print(f"SUPERVISOR worker {c.pid} exited with {rc}; restarting", flush=True)
                children[i] = subprocess.Popen(cmd, stdout=subprocess.DEVNULL)
        time.sleep(0.5)
    for c in children:
        c.terminate()
    for c in children:
        try:
            c.wait(10)
        except subprocess.TimeoutExpired:
            c.kill()
    return code


def _passthrough(a) -> list[str]:
    out = ["--models-dir", str(a.models_dir), "--lock", str(a.lock), "--host", a.host, "--port", str(a.port), "--intra-op", str(a.intra_op)]
    return out + (["--model", a.model] if a.model else [])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="suci-ml-worker", description=__doc__.split("\n")[0])
    ap.add_argument("--models-dir", required=True, help="folder holding one sub-folder per model (named as in models.lock)")
    ap.add_argument("--lock", default=str(DEFAULT_LOCK))
    ap.add_argument("--model", default=None, help="model name in models.lock (default: the lock's default)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=50061)
    ap.add_argument("--intra-op", type=int, default=1, help="ONNX Runtime intra-op threads per process (default 1)")
    ap.add_argument("--processes", type=int, default=1)
    args = ap.parse_args(argv)
    if args.processes > 1:
        # verify once up front so a bad model fails fast and loudly, before N processes are forked
        try:
            verify(Path(args.models_dir), Path(args.lock), args.model)
        except ModelIntegrityError as e:
            print(f"REFUSED: {e}", file=sys.stderr, flush=True)
            return 3
        return supervise(args)
    return serve_one(args)


if __name__ == "__main__":
    sys.exit(main())

# Copyright (c) 2026 Ashutosh Sinha. All rights reserved. Sūci ML. Proprietary: see LICENSE.
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import grpc
import pytest

from suci_ml._gen import ml_pb2, ml_pb2_grpc

MODELS_DIR = Path(os.environ.get("SUCI_MODELS_DIR", Path.home() / "suci-bench-scratch/models"))
ROOT = Path(__file__).resolve().parents[1]
MODEL = "gliner_medium-v2.1"
EMBED_MODEL = "multilingual-e5-small"

needs_embed_model = pytest.mark.skipif(
    not (MODELS_DIR / EMBED_MODEL / "model.onnx").exists(), reason=f"embedding model files not in {MODELS_DIR}"
)
needs_model = pytest.mark.skipif(not (MODELS_DIR / MODEL / "model.onnx").exists(), reason=f"model files not in {MODELS_DIR}")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Worker:
    def __init__(self, processes: int = 1, lock: Path | None = None, intra_op: int = 1, model: str | None = None):
        self.port = free_port()
        cmd = [sys.executable, "-m", "suci_ml.worker", "--models-dir", str(MODELS_DIR), "--port", str(self.port),
               "--processes", str(processes), "--intra-op", str(intra_op)]
        self.model = model
        if model:
            cmd += ["--model", model]
        if lock:
            cmd += ["--lock", str(lock)]
        self.processes = processes
        self.proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def wait_ready(self, timeout: float = 240):
        """Ready when `processes` distinct connections have all been answered (each child answers Info)."""
        deadline = time.time() + timeout
        ok = 0
        while time.time() < deadline and self.proc.poll() is None:
            try:
                ch = grpc.insecure_channel(f"127.0.0.1:{self.port}")
                if self.model == EMBED_MODEL:
                    ml_pb2_grpc.EmbedStub(ch).Texts(ml_pb2.EmbedRequest(kind=ml_pb2.QUERY), timeout=2)
                else:
                    ml_pb2_grpc.ExtractStub(ch).Info(ml_pb2.InfoRequest(), timeout=2)
                ch.close()
                ok += 1
                if ok >= 3:
                    time.sleep(2 if self.processes > 1 else 0)  # let the remaining children come up
                    return self
            except grpc.RpcError:
                ok = 0
                time.sleep(0.5)
        raise RuntimeError(f"worker not ready, rc={self.proc.poll()}")

    def stub(self):
        # several channels so that, with N processes, requests reach more than one of them
        self._chs = [grpc.insecure_channel(f"127.0.0.1:{self.port}", options=[("grpc.use_local_subchannel_pool", 1)]) for _ in range(max(4, self.processes * 2))]
        return [(ml_pb2_grpc.EmbedStub if self.model == EMBED_MODEL else ml_pb2_grpc.ExtractStub)(c) for c in self._chs]

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        for stream in (self.proc.stdout, self.proc.stderr):
            if stream:
                stream.close()


@pytest.fixture(scope="session")
def worker1():
    w = Worker(1).wait_ready()
    yield w
    w.stop()

# Copyright (c) 2026 Ashutosh Sinha. All rights reserved. Sūci ML. Proprietary: see LICENSE.
import json
import subprocess
import sys
import time

import grpc
import numpy as np
import pytest

from conftest import EMBED_MODEL, MODELS_DIR, ROOT, Worker, needs_embed_model
from sentences import SENTENCES
from suci_ml._gen import ml_pb2
from suci_ml.embed_engine import EmbedEngine, cpu_isa

pytestmark = needs_embed_model

# the same sentence in English, French and German, and one about something else in each language
CAPITAL = [
    "The bank must hold enough capital to cover its credit losses.",
    "La banque doit détenir suffisamment de fonds propres pour couvrir ses pertes de crédit.",
    "Die Bank muss genügend Eigenkapital halten, um ihre Kreditverluste zu decken.",
]
UNRELATED = [
    "The office kitchen is closed for cleaning on Friday afternoon.",
    "La cuisine du bureau est fermée pour nettoyage vendredi après-midi.",
    "Die Büroküche ist am Freitagnachmittag wegen Reinigung geschlossen.",
]


def request(texts, kind=ml_pb2.PASSAGE, **kw):
    return ml_pb2.EmbedRequest(passages=[ml_pb2.Passage(id=f"p{i}", text=t) for i, t in enumerate(texts)], kind=kind, **kw)


def wire(resp) -> bytes:
    return resp.SerializeToString(deterministic=True)


def matrix(resp) -> np.ndarray:
    return np.asarray([v.values for v in resp.vectors], dtype=np.float64)


@pytest.fixture(scope="module")
def engine():
    return EmbedEngine(MODELS_DIR / EMBED_MODEL)


@pytest.fixture(scope="module")
def worker():
    w = Worker(1, model=EMBED_MODEL).wait_ready()
    yield w
    w.stop()


def test_a_translation_is_nearer_than_an_unrelated_sentence(worker):
    v = matrix(worker.stub()[0].Texts(request(CAPITAL + UNRELATED)))
    near = v @ v.T
    print("\nSIMILARITY\n", np.round(near, 3))
    for group in ((0, 1, 2), (3, 4, 5)):
        others = [i for i in range(6) if i not in group]
        for a in group:
            assert min(near[a, b] for b in group) > max(near[a, o] for o in others), a
    q = matrix(worker.stub()[0].Texts(request(["Wie viel Eigenkapital braucht eine Bank?"], kind=ml_pb2.QUERY)))[0]
    assert min(v[:3] @ q) > max(v[3:] @ q), "a question finds the passages in every language"


def test_answers_carry_ids_unit_half_precision_vectors_and_runtime_facts(worker):
    lock = json.loads((ROOT / "models/models.lock").read_text())["models"][EMBED_MODEL]["files"]
    r = worker.stub()[0].Texts(request(CAPITAL, model_sha256=lock["model.onnx"]["sha256"]))
    assert list(r.ids) == ["p0", "p1", "p2"] and r.dimension == 384 and r.model == EMBED_MODEL and r.truncated == 0
    v = matrix(r)
    assert v.shape == (3, 384) and np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-3)
    assert (v == v.astype(np.float16).astype(np.float64)).all()
    assert r.runtime.model_sha256 == lock["model.onnx"]["sha256"] and r.runtime.tokenizer_sha256 == lock["tokenizer.json"]["sha256"]
    assert r.runtime.intra_op_threads == 1 and r.runtime.onnxruntime_version and r.runtime.decoder_version
    assert r.runtime.cpu_isa == cpu_isa()


def test_the_original_form_still_works_and_the_kind_matters(worker):
    stub = worker.stub()[0]
    passages = stub.Texts(request(CAPITAL))
    assert list(stub.Texts(ml_pb2.EmbedRequest(texts=CAPITAL, purpose="passage")).vectors) == list(passages.vectors)
    assert list(stub.Texts(request(CAPITAL, kind=ml_pb2.QUERY)).vectors) != list(passages.vectors)


def test_a_vector_does_not_depend_on_its_neighbours_a_restart_or_the_process_count(worker):
    texts = SENTENCES[:12]
    whole = worker.stub()[0].Texts(request(texts))
    assert list(worker.stub()[0].Texts(request(texts[5:6])).vectors) == [whole.vectors[5]], "alone or among others"
    many = Worker(3, model=EMBED_MODEL).wait_ready()
    try:
        assert {wire(s.Texts(request(texts))) for s in many.stub()} == {wire(whole)}
    finally:
        many.stop()


def test_a_long_text_is_cut_and_counted(worker):
    r = worker.stub()[0].Texts(request(["capital " * 2000, "short"]))
    assert r.truncated == 1 and len(r.vectors) == 2


@pytest.mark.parametrize("bad,code", [
    ({"kind": ml_pb2.EMBED_KIND_UNSPECIFIED}, grpc.StatusCode.INVALID_ARGUMENT),
    ({"model_sha256": "f" * 64}, grpc.StatusCode.FAILED_PRECONDITION),
])
def test_bad_requests_are_refused(worker, bad, code):
    with pytest.raises(grpc.RpcError) as e:
        worker.stub()[0].Texts(request(["x"], **bad))
    assert e.value.code() == code
    with pytest.raises(grpc.RpcError) as e:
        worker.stub()[0].Texts(request(["x"] * 257))
    assert e.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_a_changed_model_file_is_refused_at_start(tmp_path):
    lock = json.loads((ROOT / "models/models.lock").read_text())
    lock["models"][EMBED_MODEL]["files"]["config.json"]["sha256"] = "0" * 64
    bad = tmp_path / "models.lock"
    bad.write_text(json.dumps(lock))
    out = subprocess.run([sys.executable, "-m", "suci_ml.worker", "--models-dir", str(MODELS_DIR), "--lock", str(bad), "--model", EMBED_MODEL,
                          "--port", "0"], capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert out.returncode == 3 and "does not match" in out.stderr


def test_throughput_report(engine):
    docs = ["passage: " + " ".join((" ".join(SENTENCES) + " ").split()[i * 20 : i * 20 + 200]) for i in range(16)]
    engine.embed(docs[0])
    t0 = time.perf_counter()
    for d in docs:
        engine.embed(d)
    print("\nTHROUGHPUT", round(len(docs) / (time.perf_counter() - t0), 1), "passages/s,", round(np.mean([len(d.split()) for d in docs])), "words each, 1 process")

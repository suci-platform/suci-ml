# Copyright (c) 2026 Ashutosh Sinha. All rights reserved. Sūci ML. Proprietary: see LICENSE.
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import grpc
import pytest

from conftest import MODEL, MODELS_DIR, ROOT, Worker, needs_model
from sentences import LABELS, SENTENCES
from suci_ml._gen import ml_pb2
from suci_ml.gliner_engine import GlinerEngine, split_words

pytestmark = needs_model

REVISION = "40ec419335d09393f298636f471328b722c6da9e"


def request(texts, labels=LABELS, **kw):
    return ml_pb2.EntitiesRequest(passages=[ml_pb2.Passage(id=f"p{i}", text=t) for i, t in enumerate(texts)], labels=labels, **kw)


def wire(resp) -> bytes:
    return resp.SerializeToString(deterministic=True)


@pytest.fixture(scope="module")
def engine():
    return GlinerEngine(MODELS_DIR / MODEL)


# ---- golden: the reference gliner package (dev extra) -------------------------------------------------------------------------
def test_golden_equality_with_reference_package(engine):
    gliner = pytest.importorskip("gliner")
    hub = pytest.importorskip("huggingface_hub")
    os.environ["HF_HUB_OFFLINE"] = "1"
    ref = gliner.GLiNER.from_pretrained(hub.snapshot_download("urchade/gliner_medium-v2.1", revision=REVISION))
    total = 0
    for s in SENTENCES:
        mine = [(e.start, e.end, e.label, e.score) for e in engine.entities(s, LABELS, 0.5)]
        theirs = ref.predict_entities(s, LABELS, flat_ner=True, threshold=0.5) if s.strip() else []
        theirs = sorted(((x["start"], x["end"], x["label"], round(x["score"], 4)) for x in theirs), key=lambda x: x[:3])
        assert [m[:3] for m in mine] == [t[:3] for t in theirs], s
        assert all(abs(m[3] - t[3]) <= 1.5e-4 for m, t in zip(mine, theirs)), s  # torch vs ORT float noise, then rounded
        total += len(mine)
    assert total >= 50  # the set is not vacuous


def test_word_splitting_matches_gliner_regex():
    assert [w for w, _, _ in split_words("EU-wide CRR_2 rules, 25.5%!")] == ["EU-wide", "CRR_2", "rules", ",", "25", ".", "5", "%", "!"]


# ---- offsets are Unicode code points ------------------------------------------------------------------------------------------
def test_code_point_offsets_with_emoji_accents_cjk(engine):
    texts = [
        "😀😀 Société Générale a signé avec Banco Santander SA le 12 mars; l'ECB a approuvé.",
        "東京の三菱UFJ銀行 and Mizuho Bank, Ltd. signed with the Bank of Japan in Tōkyō.",
        "👩‍💼 Deutsche Bank AG paid €5 million to the European Central Bank.",
    ]
    found = 0
    for t in texts:
        for e in engine.entities(t, LABELS, 0.3):
            assert t[e.start : e.end] == e.text  # Python str indexing is by code point
            found += 1
            if "😀" in t or "👩" in t:
                utf16 = len(t[: e.start].encode("utf-16-le")) // 2
                assert utf16 > e.start  # the offset is NOT a UTF-16 unit offset
    assert found >= 4


# ---- determinism --------------------------------------------------------------------------------------------------------------
def test_same_input_twice_is_byte_identical_and_restart_and_process_count(worker1):
    texts = SENTENCES[:8]
    stubs = worker1.stub()
    a = wire(stubs[0].Entities(request(texts)))
    b = wire(stubs[1].Entities(request(texts)))
    assert a == b
    worker1.proc.terminate()
    worker1.proc.wait(20)  # a real restart: the first process is gone before the second starts

    restarted = Worker(1).wait_ready()  # a fresh process
    c = wire(restarted.stub()[0].Entities(request(texts)))
    restarted.stop()
    assert a == c

    four = Worker(4).wait_ready()
    stubs4 = four.stub()
    answers = {wire(s.Entities(request(texts))) for s in stubs4 for _ in range(2)}
    four.stop()
    assert answers == {a}


def test_info_reports_runtime_facts_and_answers_carry_them():
    w = Worker(1).wait_ready()
    try:
        stub = w.stub()[0]
        info = stub.Info(ml_pb2.InfoRequest())
        lock = json.loads((ROOT / "models/models.lock").read_text())["models"][MODEL]["files"]
        r = info.runtime
        assert r.model_id == MODEL and r.model_sha256 == lock["model.onnx"]["sha256"]
        assert r.tokenizer_sha256 == lock["tokenizer.json"]["sha256"]
        assert r.intra_op_threads == 1 and r.inter_op_threads == 1 and r.onnxruntime_version and r.decoder_version
        assert info.max_tokens == 384 and len(info.models_lock_sha256) == 64
        ans = stub.Entities(request(["Banco Example SA reports to the ECB."], model_sha256=r.model_sha256))
        assert ans.runtime.model_sha256 == r.model_sha256 and len(ans.runtime.labels_sha256) == 64
        assert [x.id for x in ans.results] == ["p0"]
        legacy = stub.Entities(ml_pb2.EntitiesRequest(text="Banco Example SA reports to the ECB.", labels=LABELS))
        assert list(legacy.entities) == list(ans.results[0].entities)  # the original single-text form still works
        # entities are ordered by (start, end, label), scores have at most 4 decimals
        ents = ans.results[0].entities
        assert [(e.start, e.end, e.label) for e in ents] == sorted((e.start, e.end, e.label) for e in ents)
        assert all(round(e.score, 4) == pytest.approx(e.score, abs=1e-7) for e in ents)
    finally:
        w.stop()


# ---- model hash: refused at start and per request -----------------------------------------------------------------------------
def test_model_hash_mismatch_refused_at_start(tmp_path):
    lock = json.loads((ROOT / "models/models.lock").read_text())
    lock["models"][MODEL]["files"]["gliner_config.json"]["sha256"] = "0" * 64
    bad = tmp_path / "models.lock"
    bad.write_text(json.dumps(lock))
    out = subprocess.run(
        [sys.executable, "-m", "suci_ml.worker", "--models-dir", str(MODELS_DIR), "--lock", str(bad), "--port", "0"],
        capture_output=True, text=True, timeout=120, cwd=ROOT,
    )
    assert out.returncode == 3 and "REFUSED" in out.stderr and "does not match" in out.stderr
    four = subprocess.run(  # the supervisor fails fast too
        [sys.executable, "-m", "suci_ml.worker", "--models-dir", str(MODELS_DIR), "--lock", str(bad), "--port", "0", "--processes", "4"],
        capture_output=True, text=True, timeout=120, cwd=ROOT,
    )
    assert four.returncode == 3


def test_model_hash_mismatch_refused_per_request():
    worker1 = Worker(1).wait_ready()
    with pytest.raises(grpc.RpcError) as ei:
        worker1.stub()[0].Entities(request(["Banco Example SA"], model_sha256="f" * 64))
    assert ei.value.code() == grpc.StatusCode.FAILED_PRECONDITION
    worker1.stop()


def test_bad_threshold_is_invalid_argument():
    worker1 = Worker(1).wait_ready()
    with pytest.raises(grpc.RpcError) as ei:
        worker1.stub()[0].Entities(request(["Banco Example SA"], threshold=1.5))
    assert ei.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    worker1.stop()


# ---- throughput (run with: nice -n 10 uv run ... pytest -s -k throughput) -------------------------------------------------------
def test_throughput_report(engine):
    docs = [" ".join(SENTENCES[i : i + 8]) for i in range(0, 16)]  # ~8 sentences, 120 to 200 words each
    engine.entities(docs[0], LABELS)  # warm up
    t0 = time.perf_counter()
    windows = sum(len(engine.entities(d, LABELS)) >= 0 for d in docs)
    dt = time.perf_counter() - t0
    words = sum(len(split_words(d)) for d in docs)
    rep = {"single_process": {"windows_per_s": round(windows / dt, 2), "docs_per_s": round(windows / dt, 2), "words_per_s": round(words / dt)}}
    print("\nTHROUGHPUT", json.dumps(rep))
    assert dt > 0

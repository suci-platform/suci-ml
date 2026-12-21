<!-- Copyright (c) 2026 Ashutosh Sinha. All rights reserved. Sūci ML. Proprietary: see LICENSE. -->
# Changelog

## Sprint 11

- Embedding worker: `Embed.Texts` over `intfloat/multilingual-e5-small` (MIT, approved by the owner, published as ONNX) on ONNX Runtime and numpy. Unit vectors of 384 half-precision values; each text is run on its own, so a vector never depends on its neighbours. Run it with `suci-ml-worker --model multilingual-e5-small`; the model's kind in `models.lock` says which service a worker answers.
- `ml.proto` (fields appended, nothing renumbered): `EmbedRequest` gains `model_sha256`, `passages`, `kind`; `EmbedResponse` gains `runtime`, `ids`, `truncated`; `RuntimeFacts` gains `cpu_isa`.
- `tools/fetch_model.py` downloads a model published as ONNX at the pinned revision and checks its hashes; `tools/make_lock.py` takes `--kind`, `--files` and `--format`.

## Unreleased (Sprint 9)

- Tier 2 entity worker: `Extract.Entities` and the new `Extract.Info` over GLiNER `urchade/gliner_medium-v2.1` (Apache-2.0) on ONNX Runtime and numpy, CPU only, no torch at run time.
- `ml.proto` (fields appended, nothing renumbered): `passages{id,text}`, `model_sha256`, `multi_label`, `results`, `RuntimeFacts`, `Info`. Offsets are Unicode code points.
- `models/models.lock` pins model files by SHA-256; the worker refuses to start on a mismatch. `tools/export_gliner.py`, `tools/make_lock.py`, `tools/gen_proto.py`, `tools/bench.py`.
- Multi-process serving (supervisor, `--processes N`). Tests: golden equality with the reference `gliner` package, determinism across restart and process count, hash refusal, code-point offsets.

## 0.1.0.dev0 (Sprint 0, 2026-12-18)

- The skeleton: the gRPC contract (`Extract`, `Embed`, `Rerank`) between Sūci Server and the workers, the package, and tests.

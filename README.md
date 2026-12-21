---
# Copyright (c) 2026 Ashutosh Sinha. All rights reserved. Sūci ML. Proprietary: see LICENSE.
product: Sūci ML
summary: Stateless model workers for Sūci. Entity extraction, embeddings, page images and re-ranking, called by Sūci Server over gRPC.
python: ">=3.12 (uv)"
status: Sprint 11, entity (GLiNER) and embedding (multilingual-e5-small) workers built; re-ranking not yet
licence: proprietary (LICENSE)
---

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="brand/suci_ml-logo.svg"><img src="brand/suci_ml-logo-light.svg" alt="Sūci ML" width="330"></picture></p>

# Sūci ML

Python is used in Sūci only where the models live. These workers are **stateless**: they keep no data, hold no keys and make no access
decisions. [Sūci Server](https://github.com/suci-platform/suci-server) sends them only what the reader may see, and records the model and version of every result
it uses, for the model cards and the Library Exam.

| Service | Purpose | Model (Release 1) |
|---|---|---|
| `Extract.Entities` | named entities with offsets | GLiNER |
| `Embed.Texts` | dense vectors; the model names its dimension | multilingual-e5-small |
| `Rerank.Score` | scores passages against a question | a cross-encoder re-ranker |

The contract is `proto/suci/ml/v1/ml.proto`. Page images (ColPali) are added in Release 2. See the [product document](https://github.com/suci-platform/suci-docs/blob/main/product/Suci_Product_Document.md), section 8.

## Tier 2 entity worker (`Extract.Entities`, `Extract.Info`)

GLiNER v2.1 on **ONNX Runtime and numpy**: no torch or `gliner` at run time. Design: [Suci_Entity_Extraction_GLiNER.md](https://github.com/suci-platform/suci-docs/blob/main/product/Suci_Entity_Extraction_GLiNER.md).

- **Model:** `urchade/gliner_medium-v2.1`, Apache-2.0 (model card: `License: apache-2.0`), revision `40ec4193...`, FP32 ONNX. Files, hashes and licence are in
  `models/models.lock`; the card is `models/gliner_medium-v2.1/card.md`. The 782 MB model is **not in git**; it lives in the folder given by `--models-dir`.
- **Pinned:** the worker hashes every file in `models.lock` and **refuses to start** (exit 3) on any difference. A request may carry `model_sha256`; a different
  model is refused with `FAILED_PRECONDITION`. Every answer carries the runtime facts (model, tokenizer, ONNX Runtime version, threads, decoder version, labels hash).
- **Repeatable:** CPU, FP32, `intra_op` threads from `--intra-op` (default 1), `inter_op` 1, sequential execution, deterministic compute, graph optimisation
  `ORT_ENABLE_EXTENDED`, one passage per run. Scores rounded to 1e-4 before the threshold; ties by (start, end, label). Offsets are **Unicode code points**.
- **Same answer, bit for bit:** tests show byte-identical responses across a repeat, a worker restart, and 1 versus 4 processes.

```bash
# one time, offline, dev only: export the model, then record it (see tools/export_gliner.py and tools/make_lock.py)
uv sync --extra export
uv run --no-sync python tools/export_gliner.py --revision <sha> --out $HOME/suci-bench-scratch/models/gliner_medium-v2.1

# run: N single-threaded processes behind one port (a small supervisor restarts any that die)
uv run --no-sync suci-ml-worker --models-dir $HOME/suci-bench-scratch/models --port 50061 --processes 4
```

Multi-process uses `SO_REUSEPORT`: the kernel spreads **connections** over the processes, so the client should keep a pool of at least N channels. Each process
holds its own copy of the model (about 1 GB of memory each). Regenerate the stubs after any `ml.proto` change with `uv run --extra dev python tools/gen_proto.py`.

**Throughput** (this machine, 24 cores, **under heavy load from other jobs: load average about 40**, `nice -n 10`; so treat these as a floor; `tools/bench.py`; 7 labels):

| Window size | 1 process | 8 processes |
|---|---|---|
| about 60 words | 3.2 windows/s | 15.2 windows/s |
| about 380 words (the largest window) | 0.47 windows/s | 1.9 windows/s |

Cost grows with window length times label count (the model scores every span of up to 12 words for every label). A document is one or more windows. Re-measure on a quiet
machine before quoting figures in `LIMITS.md`.

## Embedding worker (`Embed.Texts`)

`intfloat/multilingual-e5-small` (MIT; card in `models/multilingual-e5-small/card.md`), the publisher's own ONNX file, under the same rules: pinned files, a request
may pin `model_sha256`, one single-threaded process or several. The caller says `QUERY` or `PASSAGE` and the worker adds the prefix. At most 512 tokens
are read; `truncated` counts the texts that were longer. Vectors have unit length and 384 half-precision values. They repeat exactly on the same model, runtime and
kind of CPU, which `runtime` names (`cpu_isa`), and are not claimed to be the same elsewhere.

```bash
uv run --no-sync python tools/fetch_model.py --name multilingual-e5-small --models-dir $HOME/suci-bench-scratch/models
uv run --no-sync suci-ml-worker --models-dir $HOME/suci-bench-scratch/models --model multilingual-e5-small --port 50062 --processes 4
```

One process: 8.5 passages/s of about 176 words (24 cores, **load average about 6 from other work**, `nice -n 10`; a floor).

## Run the tests

```bash
UV_PROJECT_ENVIRONMENT=$HOME/suci-bench-scratch/venv-ml uv sync --extra dev --extra export --extra test
SUCI_MODELS_DIR=$HOME/suci-bench-scratch/models nice -n 10 uv run --no-sync pytest      # worker tests skip if the model files are absent
```

## Licence

Proprietary. All rights reserved. See [LICENSE](LICENSE).

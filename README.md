---
# Copyright (c) 2026 Ashutosh Sinha. All rights reserved. Sūci ML. Proprietary: see LICENSE.
product: Sūci ML
summary: Stateless model workers for Sūci. Entity extraction, embeddings, page images and re-ranking, called by Sūci Server over gRPC.
python: ">=3.12 (uv)"
status: Sprint 0 skeleton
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
| `Embed.Texts` | dense vectors; the model names its dimension | an ONNX embedding model |
| `Rerank.Score` | scores passages against a question | a cross-encoder re-ranker |

The contract is `proto/suci/ml/v1/ml.proto`. Page images (ColPali) are added in Release 2. See the [product document](https://github.com/suci-platform/suci-docs/blob/main/product/Suci_Product_Document.md), section 8.

## Run the tests

```bash
uv run --extra test pytest
```

## Licence

Proprietary. All rights reserved. See [LICENSE](LICENSE).

<!-- Copyright (c) 2026 Ashutosh Sinha. All rights reserved. Sūci ML. Proprietary: see LICENSE. -->
# Model card: gliner_medium-v2.1 (Tier 2 entity extraction)

| | |
|---|---|
| Source | https://huggingface.co/urchade/gliner_medium-v2.1 (urchade, "GLiNER: Generalist Model for NER using Bidirectional Transformer", arXiv 2311.08526) |
| Revision | `40ec419335d09393f298636f471328b722c6da9e` |
| Licence | **Apache-2.0** (model card metadata: `License: apache-2.0`, read 2026-12-19; the `small` and `medium` v2.1 repositories carry the same tag) |
| Backbone | microsoft/deberta-v3-base, span mode `markerV0`, `max_width` 12, `max_len` 384 words, about 0.2 B parameters |
| Format used | ONNX, FP32, opset 19, exported once with `tools/export_gliner.py` (gliner 0.2.30, torch 2.9.1 CPU); the original PyTorch weights are never loaded at run time |
| SHA-256 | `model.onnx` 5d8cbb08684d18b341863225e4aa3834f65861b0624bc4daa091b6d5a1c63c39; `tokenizer.json` 1731c431e5e851a4a73487b5bbfbef265b29ab64de190c402b4e6df9ce2cb0ab; `gliner_config.json` a8f3c2ec...8ae7d (full values in `models/models.lock`, which is authoritative) |
| Stored | outside git (782 MB), under the worker's `--models-dir`, in a folder named after the model |

## Intended use
Zero-shot named-entity extraction (Tier 2) over bank documents: counterparties, regulators, regulations, products, people, places, amounts, with the
labels supplied per request. Results are stored as probabilistic *mentions*, never as ontology facts.

## Known limits
- English-centred. The model was trained on synthetic data produced by an LLM; the card does not report a banking-specific evaluation.
- Labels are free text, and quality depends on their wording; short, concrete labels work best.
- Window of at most 384 words; spans up to 12 words. Longer text must be cut into windows by the caller.
- Scores are not calibrated probabilities. A threshold of 0.5 is a starting point, to be tuned on the bank's own labelled sample.
- Not evaluated for bias or for non-English text. Part of the model-risk file (OSFI E-23, SR 11-7): the owner confirms the model before it
  runs on real documents.

## Owner approval

Approved by the owner on 2026-12-19 as the Tier 2 model for real documents (licence Apache-2.0, revision 40ec419335d09393f298636f471328b722c6da9e; model.onnx SHA-256 as in models.lock).

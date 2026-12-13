# 0001. Two runtime profiles: `local` and `demo`

Status: accepted (Phase 0)

## Context

The search quality we want to report comes from full sentence-transformers models running on PyTorch.
The deployed service runs on Render Free: 512 MB of RAM and 0.1 CPU. PyTorch alone does not fit
comfortably in that budget, and loading it at 0.1 CPU would make startup very slow.

## Decision

Two profiles, selected by the `PROFILE` environment variable and defined in `configs/profiles/`:

- `local`: sentence-transformers encoder (PyTorch CPU) and a float32 FAISS index (`index_type: flat`).
- `demo`: the same model exported to ONNX and quantized to int8, served with onnxruntime,
  and a FAISS SQ8 index (`index_type: sq8`). This is the deployed profile.

Both profiles are evaluated on the same splits, and the README compares them side by side.

## Consequences

- The quality cost of quantization is measured, not assumed: the README table shows both profiles.
- The served image must stay free of torch, sentence-transformers, mlflow and dvc. This is enforced by
  a test that imports every `fa` module and checks that torch is not loaded, by `poe docker-test`,
  and by the CI Docker job, which fails if `import torch` succeeds in the image.
- Libraries of the ML stack are imported lazily, and live in the `ml` dependency group only.
- Two sets of artifacts (index and encoder) have to be built; only the `demo` set is published.

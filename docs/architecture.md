# Architecture

finance-assistant separates **offline work** (data preparation, evaluation, artifact building),
which needs the full ML stack, from **serving**, which runs in a small Docker image on Render Free
(512 MB RAM, 0.1 CPU) without torch, sentence-transformers, mlflow or dvc.

```mermaid
flowchart LR
    subgraph offline["Offline (developer machine, Kaggle for fine-tuning)"]
        raw["Public datasets<br/>FiQA (EN), Sujet-Financial-RAG-FR"]
        data["data/processed/<br/>Parquet, tracked by DVC"]
        eval["Evaluation<br/>eval/results/*.json + MLflow"]
        build["Artifact build<br/>BM25 index, FAISS index,<br/>ONNX int8 encoder, passages SQLite"]
        lock["artifacts.lock.json<br/>name, url, sha256, size"]
        raw --> data --> eval
        data --> build --> lock
        build --> eval
    end

    releases[("GitHub Releases<br/>artifacts-vX.Y.Z")]
    build -- "gh release create<br/>(manual, confirmed)" --> releases

    subgraph github["GitHub"]
        ci["CI workflow<br/>lint, tests, quality gate,<br/>Docker build check"]
        rel["Release workflow (tag v*)<br/>deploy hook ?ref=sha,<br/>wait for /version, smoke test"]
    end
    lock --> ci

    subgraph render["Render Free"]
        dockerbuild["Docker build<br/>download artifacts listed in the lock,<br/>verify sha256"]
        api["FastAPI (profile demo)<br/>/health, /ready, /version, /v1/search"]
        dockerbuild --> api
    end

    rel -- "deploy hook" --> dockerbuild
    releases -- "HTTPS download" --> dockerbuild
    rel -- "smoke test" --> api
```

## Flow

1. **Data**: datasets are downloaded and normalized into `data/processed/` (frozen, tracked by DVC,
   remote in a local folder outside the repository).
2. **Evaluation**: each run writes `eval/results/<profile>__<corpus>__<run>.json` and logs to MLflow
   (`sqlite:///mlflow.db`, experiment `p1-search`). Every number in the README comes from these JSON files.
3. **Artifacts**: indexes, the quantized ONNX encoder and the passages SQLite are built offline,
   uploaded to a GitHub Release, and pinned in `artifacts.lock.json` with their sha256.
4. **Image**: `docker/Dockerfile` installs only the runtime dependencies, downloads the artifacts listed in
   the lock and refuses any file whose sha256 differs. `ARTIFACTS_SOURCE=local` copies `artifacts/` instead,
   to test an image before the release.
5. **Deployment**: auto-deploy is off. Pushing a tag `v*` runs the release workflow, which calls the Render
   deploy hook with the tag's commit, waits until `/version` reports that sha, runs `fa.smoke`, then
   creates the GitHub Release.

## Runtime profiles

| Profile | Encoder | Index | Used for |
|---|---|---|---|
| `local` | sentence-transformers (PyTorch CPU) | FAISS float32 (flat) | Reference quality, development |
| `demo` | ONNX, int8-quantized | FAISS SQ8 | Deployed service |

See [decisions/0001-two-profiles.md](decisions/0001-two-profiles.md) and
[decisions/0002-render-free.md](decisions/0002-render-free.md).

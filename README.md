# finance-assistant

Bilingual (English / French) search over financial passages, built as a small, measured and deployable
system. Version 0.1 retrieves passages from FiQA (EN) and Sujet-Financial-RAG-FR (FR) with BM25,
dense or hybrid retrieval, and runs on a free 512 MB cloud instance.

> **Status: work in progress.** The service runs at <https://finance-assistant-o6rd.onrender.com>
> (`/health`, `/version`); the search endpoint arrives with v0.1.

## Architecture

Offline work (data, evaluation, index and model building) uses the full ML stack. The served image runs
an int8 ONNX encoder and compact indexes, without PyTorch. See [docs/architecture.md](docs/architecture.md).

## Quickstart

Requirements: [uv](https://docs.astral.sh/uv/) and Git. Docker is only needed for `docker-build` and
`docker-test`. uv installs Python 3.12 if it is missing.

### Windows (PowerShell)

```powershell
git clone https://github.com/zounoogo/finance-assistant.git
cd finance-assistant
uv sync --all-groups
Copy-Item .env.example .env
uv run poe lint
uv run poe test
uv run poe serve   # http://127.0.0.1:10000/health
```

### Linux

```bash
git clone https://github.com/zounoogo/finance-assistant.git
cd finance-assistant
uv sync --all-groups
cp .env.example .env
uv run poe lint
uv run poe test
uv run poe serve   # http://127.0.0.1:10000/health
```

Without artifacts, the API starts in "no artifacts" mode: `/health` returns 200 and `/ready` returns 503.

### Main tasks

| Command | Purpose |
|---|---|
| `uv run poe lint` | `ruff check` and `ruff format --check` |
| `uv run poe test` | Fast tests, no network |
| `uv run poe serve` | Run the API locally |
| `uv run poe docker-build` | Build the Docker image |
| `uv run poe docker-test` | Run the image with 512 MB / 0.1 CPU limits and smoke-test it |

## Results

Generated from `eval/results/*.json` by `uv run poe report`. Do not edit by hand.

<!-- RESULTS:START -->
| Corpus | Profile | Run | Mode | Model | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | p50 (ms) | p95 (ms) | Peak RAM (MiB) |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fiqa | local | bm25 | bm25 | bm25s (stemmed) | 0.2514 | 0.3178 | 0.5593 | 0.3075 | 0.6 | 1.4 | 559 |
| fiqa | local | dense | dense | intfloat/multilingual-e5-small | 0.3330 | 0.3912 | 0.6578 | 0.4086 | 47.7 | 54.8 | 1090 |
| fiqa | local | dense-ft | dense | artifacts/models/e5-small-sujet-ft | 0.3074 | 0.3765 | 0.6332 | 0.3772 | 52.3 | 89.3 | 1085 |
| fiqa | local | hybrid | hybrid | intfloat/multilingual-e5-small | 0.3488 | 0.4249 | 0.6616 | 0.4185 | 51.5 | 82.0 | 1597 |
| fiqa | local | hybrid-ft | hybrid | artifacts/models/e5-small-sujet-ft | 0.3370 | 0.4093 | 0.6443 | 0.4052 | 53.2 | 97.7 | 1866 |
| sujet | local | bm25 | bm25 | bm25s (no stemming) | 0.6945 | 0.8801 | 0.9793 | 0.6348 | 0.3 | 0.5 | 559 |
| sujet | local | dense | dense | intfloat/multilingual-e5-small | 0.3530 | 0.5401 | 0.8304 | 0.2948 | 36.2 | 51.1 | 1371 |
| sujet | local | dense-ft | dense | artifacts/models/e5-small-sujet-ft | 0.5631 | 0.7750 | 0.9603 | 0.4957 | 35.8 | 48.1 | 1298 |
| sujet | local | hybrid | hybrid | intfloat/multilingual-e5-small | 0.5729 | 0.7742 | 0.9777 | 0.5091 | 34.2 | 50.6 | 1597 |
| sujet | local | hybrid-ft | hybrid | artifacts/models/e5-small-sujet-ft | 0.6746 | 0.8784 | 0.9892 | 0.6096 | 36.2 | 55.3 | 1866 |
| sujet | local | marsilia | dense | sujet-ai/Marsilia-Embeddings-FR-Base | 0.5563 | 0.7874 | 0.9760 | 0.4828 | 111.4 | 180.0 | 1866 |
<!-- RESULTS:END -->

## Roadmap

| Version | Scope | Status |
|---|---|---|
| v0.1 | Search: BM25, dense and hybrid retrieval over EN/FR financial passages, `/v1/search` | In progress |
| v0.2 | RAG: answers grounded in retrieved passages | Planned |
| v0.3 | Agent: multi-step tasks with tools | Planned |
| v0.4 | Guardrails | Planned |

Each version is deployed online.

## Documentation

- [Architecture](docs/architecture.md)
- [Decisions](docs/decisions/)
- [Changelog](CHANGELOG.md)

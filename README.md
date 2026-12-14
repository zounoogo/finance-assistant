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
| sujet | local | bm25 | bm25 | bm25s (no stemming) | 0.6945 | 0.8801 | 0.9793 | 0.6348 | 0.3 | 0.5 | 559 |
| sujet | local | dense | dense | intfloat/multilingual-e5-small | 0.3530 | 0.5401 | 0.8304 | 0.2948 | 36.2 | 51.1 | 1371 |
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

# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- LLM settings are now one nested block (`llm.backend`, `llm.model`, `llm.rpm`, `llm.daily_budget`,
  `llm.timeout_s`). The environment variables `LLM_BACKEND`, `LLM_MODEL` and `LLM_TIMEOUT_S` become
  `LLM__BACKEND`, `LLM__MODEL` and `LLM__TIMEOUT_S`.

### Added

- Profile fields for P2: corpora `financebench` and `qonto`, `reranker`, `llm`, `generation`.

## [0.1.0]

### Added

- Project skeleton managed by uv (Python 3.12), with ruff, pytest and poethepoet tasks.
- Profile-based settings (`local`, `demo`) loaded from YAML, overridable by environment variables.
- SQLite cache and LLM client with ollama, gemini and fake backends (used from v0.2).
- API skeleton: `/health`, `/ready`, `/version`, JSON logs with request IDs, per-IP rate limiting.
- Artifact lock file with sha256-verified download, and a release preparation script.
- Multi-stage Docker image without PyTorch, a smoke test, and a Docker test under Render Free limits.
- CI and release workflows, Render Blueprint, deploy-and-verify helpers.
- MLflow tracking helper (SQLite backend, experiment `p1-search`) and DVC setup.
- Starting documentation: architecture, decision records, progress log.
- Data preparation for FiQA and Sujet-Financial-RAG-FR at pinned revisions, tracked by DVC, with a data card.
- Evaluation module: nDCG, Recall and MRR, a runner with latency and RAM measurements, and a README results table generator.
- BM25, dense (FAISS) and hybrid (RRF) retrieval, evaluated on both corpora.
- Fine-tuning of e5-small on Sujet-FR, and a Marsilia reference run.
- int8 ONNX encoder and SQ8 indexes for the served profile, with a parity check.
- `GET /v1/search` and a search page without external dependencies.
- Reference queries in the smoke test and a quality gate against `eval/baseline.json`.

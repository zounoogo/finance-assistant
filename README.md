<h1 align="center">finance-assistant</h1>

<p align="center">Search and cited answers over financial documents, in English and French</p>

<p align="center">
  <a href="https://github.com/zounoogo/finance-assistant/actions/workflows/ci.yml"><img src="https://github.com/zounoogo/finance-assistant/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/Python_3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/ONNX_int8-005CED?style=flat-square&logo=onnx&logoColor=white" alt="ONNX int8">
  <img src="https://img.shields.io/badge/MLflow-0194E2?style=flat-square&logo=mlflow&logoColor=white" alt="MLflow">
  <img src="https://img.shields.io/badge/DVC-945DD6?style=flat-square&logo=dvc&logoColor=white" alt="DVC">
</p>

<p align="center"><a href="https://finance-assistant-o6rd.onrender.com">Live demo</a> · <a href="#architecture">Architecture</a> · <a href="#quickstart">Quickstart</a> · <a href="#results">Results</a> · <a href="#limits">Limits</a></p>

Bilingual (English / French) search over financial passages with BM25, dense and hybrid retrieval,
and answers with citations over financial reports and banking help pages (RAG). Everything is
measured offline and served on a free 512 MB cloud instance.

**Demo:** <https://finance-assistant-o6rd.onrender.com> (the free instance sleeps; waking it takes about a minute).

## Architecture

```mermaid
flowchart LR
  subgraph Offline [Offline: full ML stack]
    D[FiQA + Sujet-FR<br/>pinned revisions, DVC] --> E[Evaluation<br/>MLflow, eval/results]
    D --> F[e5-small fine-tuned<br/>on Kaggle]
    F --> Q[ONNX int8 encoder]
    D --> I[BM25 + SQ8 indexes<br/>passages.sqlite]
  end
  Q --> R[GitHub Release<br/>sha256 in artifacts.lock.json]
  I --> R
  subgraph Served [Render: no PyTorch]
    A[FastAPI /v1/search] --> B[BM25]
    A --> C[ONNX encoder + FAISS]
    B --> H[RRF, k = 60]
    C --> H
  end
  R --> A
  A2[FastAPI /v1/ask] --> H
  H --> P[top passages as<br/>untrusted data] --> G[Gemini API] --> V[citation and<br/>number checks]
  A2 -.->|no key, quota or error| P
```

Details in [docs/architecture.md](docs/architecture.md).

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
uv run python -m fa.artifacts download --dest artifacts/serve
uv run poe serve   # http://127.0.0.1:10000
```

### Linux

```bash
git clone https://github.com/zounoogo/finance-assistant.git
cd finance-assistant
uv sync --all-groups
cp .env.example .env
uv run poe lint
uv run poe test
uv run python -m fa.artifacts download --dest artifacts/serve
uv run poe serve   # http://127.0.0.1:10000
```

The download needs the published v0.1.0 artifacts release. Without artifacts, the API starts anyway:
`/health` returns 200, `/ready` and `/v1/search` return 503.

```
GET  /v1/search?q=...&corpus=fiqa|sujet&mode=bm25|dense|hybrid&k=1..20
POST /v1/ask      {"question": "...", "corpus": "financebench|qonto|sujet", "k": 5, "generate": true}
GET  /v1/examples
```

### Main tasks

| Command | Purpose |
|---|---|
| `uv run poe lint` | `ruff check` and `ruff format --check` |
| `uv run poe test` | Fast tests, no network |
| `uv run poe serve` | Run the API locally (profile demo) |
| `uv run poe data` | Download and prepare the datasets |
| `uv run poe eval` | Evaluate experiments into `eval/results/` |
| `uv run poe artifacts` | Build the served indexes |
| `uv run poe gate` | Fail if demo metrics drop below `eval/baseline.json` |
| `uv run poe docker-build` | Build the Docker image |
| `uv run poe docker-test` | Run the image with 512 MB / 0.1 CPU limits and smoke-test it |
| `uv run poe ingest-pdfs` | Download the FinanceBench PDFs and chunk them page by page |
| `uv run poe eval-retrieval` | Retrieval evaluation on the RAG corpora |
| `uv run poe eval-rag` | Generation evaluation (calls the model, through the cache) |
| `uv run poe judge-calibrate` | Compare the LLM judge with hand labels |
| `uv run poe error-analysis` | Classify the failed answers |

## Results

Generated from `eval/results/*.json` by `uv run poe report`. Do not edit by hand.

<!-- RESULTS:START -->
| Corpus | Profile | Run | Mode | Model | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | p50 (ms) | p95 (ms) | Peak RAM (MiB) |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fiqa | demo | bm25 | bm25 | bm25s (stemmed) | 0.2514 | 0.3178 | 0.5593 | 0.3075 | 0.7 | 1.2 | 588 |
| fiqa | demo | dense | dense | artifacts/models/e5-small-sujet-ft (onnx int8) | 0.3029 | 0.3675 | 0.6332 | 0.3736 | 93.9 | 107.1 | 1001 |
| fiqa | demo | hybrid | hybrid | artifacts/models/e5-small-sujet-ft (onnx int8) | 0.3363 | 0.4062 | 0.6416 | 0.4063 | 92.8 | 108.3 | 1099 |
| fiqa | local | bm25 | bm25 | bm25s (stemmed) | 0.2514 | 0.3178 | 0.5593 | 0.3075 | 0.6 | 1.4 | 559 |
| fiqa | local | dense | dense | intfloat/multilingual-e5-small | 0.3330 | 0.3912 | 0.6578 | 0.4086 | 47.7 | 54.8 | 1090 |
| fiqa | local | dense-ft | dense | artifacts/models/e5-small-sujet-ft | 0.3074 | 0.3765 | 0.6332 | 0.3772 | 52.3 | 89.3 | 1085 |
| fiqa | local | hybrid | hybrid | intfloat/multilingual-e5-small | 0.3488 | 0.4249 | 0.6616 | 0.4185 | 51.5 | 82.0 | 1597 |
| fiqa | local | hybrid-ft | hybrid | artifacts/models/e5-small-sujet-ft | 0.3370 | 0.4093 | 0.6443 | 0.4052 | 53.2 | 97.7 | 1866 |
| sujet | demo | bm25 | bm25 | bm25s (no stemming) | 0.6945 | 0.8801 | 0.9793 | 0.6348 | 0.3 | 0.8 | 588 |
| sujet | demo | dense | dense | artifacts/models/e5-small-sujet-ft (onnx int8) | 0.5566 | 0.7676 | 0.9603 | 0.4893 | 36.8 | 48.3 | 1001 |
| sujet | demo | hybrid | hybrid | artifacts/models/e5-small-sujet-ft (onnx int8) | 0.6715 | 0.8710 | 0.9901 | 0.6077 | 36.3 | 48.7 | 1099 |
| sujet | local | bm25 | bm25 | bm25s (no stemming) | 0.6945 | 0.8801 | 0.9793 | 0.6348 | 0.3 | 0.5 | 559 |
| sujet | local | dense | dense | intfloat/multilingual-e5-small | 0.3530 | 0.5401 | 0.8304 | 0.2948 | 36.2 | 51.1 | 1371 |
| sujet | local | dense-ft | dense | artifacts/models/e5-small-sujet-ft | 0.5631 | 0.7750 | 0.9603 | 0.4957 | 35.8 | 48.1 | 1298 |
| sujet | local | hybrid | hybrid | intfloat/multilingual-e5-small | 0.5729 | 0.7742 | 0.9777 | 0.5091 | 34.2 | 50.6 | 1597 |
| sujet | local | hybrid-ft | hybrid | artifacts/models/e5-small-sujet-ft | 0.6746 | 0.8784 | 0.9892 | 0.6096 | 36.2 | 55.3 | 1866 |
| sujet | local | marsilia | dense | sujet-ai/Marsilia-Embeddings-FR-Base | 0.5563 | 0.7874 | 0.9760 | 0.4828 | 80.6 | 101.7 | 1115 |
<!-- RESULTS:END -->

The `local` profile runs PyTorch models on a float32 index; the `demo` profile is what is deployed
(int8 ONNX encoder fine-tuned on Sujet-FR, SQ8 index). Latency and RAM are measured on the development
machine, not on Render.

What the table says:

- **French:** BM25 alone beats the deployed hybrid. Fine-tuning helps dense retrieval a lot, but not enough.
- **English:** hybrid is the best mode, and fine-tuning on French data costs a little quality.
- The encoder was chosen on validation data only ([decision 0005](docs/decisions/0005-demo-encoder.md)),
  and int8 quantisation is explained in [decision 0006](docs/decisions/0006-int8-per-channel.md).

## Three failures of the deployed hybrid search

Test queries with no relevant passage in the top 10, taken from `eval/results/demo_failures.json`.

### 1. The answer is beyond the encoder's window (Sujet)

- **Query:** *Dans combien de pays la Société Générale est-elle présente ?*
- **Expected:** passage `77fc0a2f56787ddb`, which starts with balance-sheet definitions and mentions « 6 5 pays » further down.
- **Returned:** passages of the SG SCF annual report about risk and strategy.
- **Diagnosis:** the passage is 830 tokens long and the answer starts after token 600, while the encoder
  reads 512. The chunk also mixes unrelated topics and the PDF extraction split "65" into "6 5".
  Splitting long passages is the obvious fix.

### 2. Several passages hold the answer (Sujet)

- **Query:** *Quel est le Résultat net part du Groupe pour T1-24 2023 et comment cela se compare-t-il aux résultats des années précédentes ?*
- **Expected:** passage `13db0686cd260832` (net asset value table with yearly columns).
- **Returned first:** passage `06d0b1681537a71e`, the consolidated results table, which gives the group net
  income of T1-24 and T1-23.
- **Diagnosis:** the question is ambiguous and the returned table is a reasonable answer. Sujet-FR has one
  positive passage per question, so this counts as a miss.

### 3. Incomplete relevance judgements (FiQA)

- **Query:** *Finance, Social Capital IPOA.U*
- **Expected:** passage `323768`, about stock warrants in general; it never mentions IPOA.
- **Returned first:** passage `125355`, which explains IPOA.U units and their warrants.
- **Diagnosis:** the returned passage looks more useful than the judged one. Unjudged passages count as
  non-relevant, so the metrics understate quality here.

## Answers with citations (v0.2)

`POST /v1/ask` retrieves passages, asks the model to answer from them only, and checks the reply:
citations must point to a passage that was shown, and numbers missing from the passages are reported.
The passages are delimited in the prompt as untrusted data. Without a key, when the quota is spent or
when the model fails, the response says `degraded: true` and still returns the passages. The public
demo warns against typing personal data: questions go to the Gemini API, free tier.

### Retrieval on the new corpora

Generated by `uv run poe report` from `eval/results/p2__*.json`. Development data only: FinanceBench
and Qonto `dev`, Sujet-FR validation. `local` and `demo` are the two profiles; the demo serves dense
search on FinanceBench, hybrid on Qonto and BM25 on Sujet-FR.

<!-- P2-RETRIEVAL:START -->
**FinanceBench, dev (50 questions)**

| Chunking | Scope | Mode | Profile | Reranker | PageHit@1 | PageHit@5 | PageHit@10 | PageRecall@5 | DocHit@5 | DocHit@10 | p50 (ms) |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| plain | doc | bm25 | local | - | 0.220 | 0.400 | 0.460 | 0.350 | 1.000 | 1.000 | 3 |
| plain | doc | dense | local | - | 0.180 | 0.360 | 0.480 | 0.320 | 1.000 | 1.000 | 56 |
| plain | doc | hybrid | local | - | 0.220 | 0.400 | 0.480 | 0.370 | 1.000 | 1.000 | 47 |
| plain | full | bm25 | local | - | 0.120 | 0.120 | 0.160 | 0.110 | 0.440 | 0.580 | 1 |
| plain | full | dense | local | - | 0.140 | 0.240 | 0.320 | 0.220 | 0.900 | 0.960 | 78 |
| plain | full | hybrid | local | - | 0.140 | 0.220 | 0.320 | 0.200 | 0.820 | 0.900 | 68 |
| table | doc | bm25 | local | - | 0.220 | 0.420 | 0.520 | 0.370 | 1.000 | 1.000 | 7 |
| table | doc | bm25 | demo | - | 0.220 | 0.420 | 0.520 | 0.370 | 1.000 | 1.000 | 4 |
| table | doc | dense | local | - | 0.280 | 0.540 | 0.620 | 0.480 | 1.000 | 1.000 | 66 |
| table | doc | dense | demo | - | 0.260 | 0.500 | 0.660 | 0.450 | 1.000 | 1.000 | 50 |
| table | doc | hybrid | local | - | 0.300 | 0.500 | 0.660 | 0.450 | 1.000 | 1.000 | 64 |
| table | doc | hybrid | demo | - | 0.240 | 0.520 | 0.600 | 0.480 | 1.000 | 1.000 | 55 |
| table | doc | dense | local | mmarco (n=10) | 0.200 | 0.460 | 0.620 | 0.400 | 1.000 | 1.000 | 3237 |
| table | doc | hybrid | local | mmarco (n=10) | 0.180 | 0.460 | 0.660 | 0.400 | 1.000 | 1.000 | 2961 |
| table | doc | dense | local | mmarco (n=20) | 0.180 | 0.420 | 0.640 | 0.380 | 1.000 | 1.000 | 5255 |
| table | doc | hybrid | local | mmarco (n=20) | 0.180 | 0.400 | 0.640 | 0.370 | 1.000 | 1.000 | 4841 |
| table | doc | dense | local | mmarco (n=50) | 0.160 | 0.340 | 0.580 | 0.310 | 1.000 | 1.000 | 12171 |
| table | doc | hybrid | local | mmarco (n=50) | 0.160 | 0.360 | 0.540 | 0.330 | 1.000 | 1.000 | 10293 |
| table | full | bm25 | local | - | 0.100 | 0.140 | 0.180 | 0.130 | 0.480 | 0.640 | 1 |
| table | full | bm25 | demo | - | 0.100 | 0.140 | 0.180 | 0.130 | 0.480 | 0.640 | 1 |
| table | full | dense | local | - | 0.240 | 0.420 | 0.460 | 0.350 | 0.880 | 0.900 | 86 |
| table | full | dense | demo | - | 0.160 | 0.360 | 0.520 | 0.320 | 0.880 | 0.940 | 108 |
| table | full | hybrid | local | - | 0.120 | 0.320 | 0.420 | 0.270 | 0.800 | 0.900 | 83 |
| table | full | hybrid | demo | - | 0.140 | 0.280 | 0.380 | 0.250 | 0.840 | 0.900 | 111 |
| table | full | dense | local | mmarco (n=10) | 0.160 | 0.400 | 0.460 | 0.350 | 0.900 | 0.900 | 4617 |
| table | full | hybrid | local | mmarco (n=10) | 0.140 | 0.360 | 0.420 | 0.300 | 0.840 | 0.900 | 3697 |
| table | full | dense | local | mmarco (n=20) | 0.160 | 0.360 | 0.500 | 0.310 | 0.900 | 0.940 | 5153 |
| table | full | hybrid | local | mmarco (n=20) | 0.120 | 0.400 | 0.500 | 0.320 | 0.900 | 0.920 | 5402 |
| table | full | dense | local | mmarco (n=50) | 0.140 | 0.340 | 0.500 | 0.300 | 0.940 | 0.940 | 11622 |
| table | full | hybrid | local | mmarco (n=50) | 0.160 | 0.360 | 0.520 | 0.320 | 0.900 | 0.960 | 11014 |

**Qonto (dev) and Sujet-FR (validation)**

| Corpus | Split | Mode | Profile | Reranker | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | p50 (ms) |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| qonto | dev | bm25 | local | - | 0.7039 | 0.8710 | 0.9785 | 0.6501 | 0 |
| qonto | dev | bm25 | demo | - | 0.7039 | 0.8710 | 0.9785 | 0.6501 | 0 |
| qonto | dev | dense | local | - | 0.7461 | 0.9140 | 0.9785 | 0.6907 | 39 |
| qonto | dev | dense | demo | - | 0.7345 | 0.9247 | 0.9892 | 0.6736 | 22 |
| qonto | dev | hybrid | local | - | 0.8025 | 0.9355 | 0.9892 | 0.7588 | 39 |
| qonto | dev | hybrid | demo | - | 0.7783 | 0.9462 | 0.9785 | 0.7249 | 22 |
| qonto | dev | hybrid | local | me5fr (n=10) | 0.5939 | 0.6452 | 0.9892 | 0.5772 | 2879 |
| qonto | dev | hybrid | local | me5fr (n=20) | 0.5854 | 0.6237 | 0.9892 | 0.5726 | 5377 |
| qonto | dev | hybrid | local | me5fr (n=50) | 0.5828 | 0.6237 | 0.9892 | 0.5694 | 13624 |
| qonto | dev | hybrid | local | mmarco (n=10) | 0.7920 | 0.8817 | 0.9892 | 0.7622 | 2942 |
| qonto | dev | hybrid | local | mmarco (n=20) | 0.7855 | 0.8710 | 0.9892 | 0.7567 | 6174 |
| qonto | dev | hybrid | local | mmarco (n=50) | 0.7837 | 0.8817 | 0.9892 | 0.7513 | 14578 |
| sujet | val | bm25 | local | - | 0.7146 | 0.8723 | 0.9745 | 0.6639 | 0 |
| sujet | val | bm25 | demo | - | 0.7146 | 0.8723 | 0.9745 | 0.6639 | 0 |
| sujet | val | dense | local | - | 0.4301 | 0.5957 | 0.8454 | 0.3783 | 39 |
| sujet | val | dense | demo | - | 0.6197 | 0.8135 | 0.9617 | 0.5583 | 34 |
| sujet | val | hybrid | local | - | 0.6076 | 0.7709 | 0.9695 | 0.5555 | 37 |
| sujet | val | hybrid | demo | - | 0.7018 | 0.8865 | 0.9943 | 0.6425 | 35 |
| sujet | val | hybrid | local | me5fr (n=10) | 0.4830 | 0.6021 | 0.9695 | 0.4449 | 2973 |
| sujet | val | hybrid | local | me5fr (n=20) | 0.4774 | 0.5887 | 0.9695 | 0.4417 | 5607 |
| sujet | val | hybrid | local | me5fr (n=50) | 0.4650 | 0.5631 | 0.9695 | 0.4333 | 13550 |
| sujet | val | hybrid | local | mmarco (n=10) | 0.5479 | 0.6730 | 0.9695 | 0.5079 | 3102 |
| sujet | val | hybrid | local | mmarco (n=20) | 0.5465 | 0.6766 | 0.9695 | 0.5053 | 8132 |
| sujet | val | hybrid | local | mmarco (n=50) | 0.5375 | 0.6610 | 0.9695 | 0.4981 | 12140 |
<!-- P2-RETRIEVAL:END -->

### Generation on the P2 corpora

<!-- P2-GENERATION:START -->
**Generation, dev** (generator `gemini-3.5-flash-lite`, judge `gemini-3.1-flash-lite`)

| Config | n | Accuracy | Correct refusals | Unjustified refusals | Grounded numbers | PageHit | p50 (ms) | Input tokens | Calls |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| closed_book | 143 | 0.322 | - | 0.091 | - | - | 1135 | 93 | 273 |
| dense | 193 | 0.597 | 1.000 | 0.301 | 0.967 | 0.240 | 1735 | 2038 | 298 |
| hybrid | 193 | 0.642 | 1.000 | 0.249 | 0.954 | 0.220 | 1686 | 2212 | 299 |
| hybrid_rerank | 193 | 0.658 | 1.000 | 0.231 | 0.970 | 0.360 | 9066 | 2284 | 305 |
| best | 193 | 0.633 | 1.000 | 0.249 | 0.939 | 0.420 | 2071 | 2269 | 301 |
| demo | 193 | 0.580 | 1.000 | 0.260 | 0.961 | 0.360 | 1117 | 2236 | 300 |
| oracle | 143 | 0.895 | - | 0.077 | 0.864 | 1.000 | 2988 | 1032 | 279 |

**Generation, test** (generator `gemini-3.5-flash-lite`, judge `gemini-3.1-flash-lite`)

| Config | n | Accuracy | Correct refusals | Unjustified refusals | Grounded numbers | PageHit | p50 (ms) | Input tokens | Calls |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| closed_book | 317 | 0.290 | - | 0.123 | - | - | 835 | 92 | 596 |
| dense | 359 | 0.650 | 1.000 | 0.251 | 0.981 | 0.250 | 2565 | 2075 | 599 |
| hybrid | 359 | 0.704 | 1.000 | 0.207 | 0.989 | 0.300 | 1632 | 2192 | 611 |
| hybrid_rerank | 359 | 0.688 | 1.000 | 0.196 | 0.964 | 0.390 | 8570 | 2228 | 612 |
| best | 359 | 0.693 | 1.000 | 0.219 | 0.978 | 0.330 | 1408 | 2226 | 604 |
| oracle | 317 | 0.827 | - | 0.120 | 0.932 | 1.000 | 936 | 1017 | 596 |
<!-- P2-GENERATION:END -->

The judge for every row above is `gemini-3.1-flash-lite`, the fallback judge: the primary judge
(`gemma-4-31b-it`) kept answering HTTP 503, so all results were re-judged with the same model
([decision 0013](docs/decisions/0013-judge-calibration.md)). Each configuration ran once on the test
split. The `demo` configuration was only run on dev. The test split was not used to choose anything.

On the test split, `best` reaches 0.693 accuracy overall, but the two corpora behave very differently
(`rag__best__test.json`): Qonto 0.931 (n=217 judged), FinanceBench 0.190 (n=100 judged), with 72% of the
FinanceBench answerable questions refused. `oracle`, which is given the right page, reaches 0.827
overall: most of the gap comes from retrieval, not from reading.

### Error analysis

`uv run poe error-analysis -- --config best --split test` classifies the 96 failures of `best` on the
test split by rules (`eval/results/errors_best.csv`, counts in `errors_best.json`). The CSV quotes
dataset answers and is not committed until the licence question is settled.
**The categories are proposed by the script; none has been checked by hand yet** (`verified_by_hand: 0`).

| Category | Count | Share |
|---|---:|---:|
| Wrong page retrieved | 69 | 71.9% |
| Right page misread | 4 | 4.2% |
| Wrong calculation | 0 | 0.0% |
| Unjustified refusal | 20 | 20.8% |
| Other / debatable reference | 3 | 3.1% |

By corpus (from the same CSV): FinanceBench 59 retrieval misses, 20 unjustified refusals, 2 other;
Qonto 10 retrieval misses, 4 misreads, 1 other. The calculation category stays empty: ratio questions
whose inputs are missing from the context fall under retrieval or refusal in the rules, so this count
says nothing about arithmetic quality.

Examples (case ids from the CSV):

- **Wrong page** (`financebench_id_03029`): asked for 3M's FY2018 capital expenditure, the model refused
  because the passages did not contain the cash flow statement; the reference is $1577.00.
- **Misread** (`qonto-739374259c7e`): the question asks how the Qonto x Dropbox integrations work. The
  answer gives the two connection types (export and import of receipts), like the reference, but leaves
  out the setup steps the reference goes on to describe. The judge marked it incorrect: this case may
  be an over-strict judgement as much as a misreading.
- **Unjustified refusal** (`financebench_id_03856`): Adobe's FY2017 operating cash flow ratio (reference
  0.83); the model said the total current liabilities were missing from the passages.
- **Other** (`financebench_id_02419`): asked whether Pfizer is spinning off a large segment in Q2 2023
  (reference: yes, Upjohn), the model answered with the separation costs. The answer is related but does
  not state the fact.

## Limits

- Sujet-FR has one positive passage per question and its questions are machine-generated.
- Sujet scores are not comparable with FiQA scores: 1,495 passages against 57,638, and the test questions
  point to 60 passages only ([data card](docs/data_card.md)).
- Passages longer than 512 tokens are truncated by the encoder.
- The free instance has 0.1 CPU and sleeps after 15 minutes without traffic.
- FinanceBench has 150 questions (50 dev, 100 test): confidence intervals are wide, and dev and test
  share reports.
- The LLM judge was calibrated on 45 hand-labelled answers, 30 of them used to tune its prompt, so
  the agreement is optimistic ([decision 0013](docs/decisions/0013-judge-calibration.md)). The judge
  used for the results is the fallback one (26 of 30 agreements on the calibration labels, against 27
  for the primary judge), and it belongs to the same model family as the generator.
- The error categories are rule-based and not yet verified by hand.
- On FinanceBench the model refuses most answerable questions: the right page is retrieved for about
  a third of them only (`PageHit` 0.330 for `best` on test).
- Table extraction from PDFs is imperfect ([decision 0008](docs/decisions/0008-chunking.md)).
- The demo runs on free tiers: a few answers per minute, then passages only.
- This is a demo, not financial advice.

## Licences

| Item | Licence on its card |
|---|---|
| [BeIR/fiqa](https://huggingface.co/datasets/BeIR/fiqa) | cc-by-sa-4.0 |
| [Sujet-Financial-RAG-FR](https://huggingface.co/datasets/sujet-ai/Sujet-Financial-RAG-FR-Dataset) | mit; source documents keep their own terms |
| [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) (base of the served model) | mit |
| [Marsilia-Embeddings-FR-Base](https://huggingface.co/sujet-ai/Marsilia-Embeddings-FR-Base) (reference only) | mit |
| [FinanceBench](https://huggingface.co/datasets/PatronusAI/financebench) | cc-by-nc-4.0: non-commercial use only |
| [Qonto open QA](https://huggingface.co/datasets/ThomasCdnns/qonto-open-qa) | mit |

The release artifacts contain passages of these datasets, under the licences above. The PDFs behind
FinanceBench are neither committed nor published.

## Roadmap

| Version | Scope | Status |
|---|---|---|
| v0.1 | Search: BM25, dense and hybrid retrieval over EN/FR financial passages, `/v1/search` | Released (v0.1.0) |
| v0.2 | RAG: answers grounded in retrieved passages, `/v1/ask` | Released (v0.2.0) |
| v0.3 | Agent: multi-step tasks with tools | Planned |
| v0.4 | Guardrails | Planned |

Each version is deployed online.

## Documentation

- [Architecture](docs/architecture.md)
- [Decisions](docs/decisions/)
- [Changelog](CHANGELOG.md)

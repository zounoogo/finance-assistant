# Data card

Prepared by `uv run poe data` (`pipelines/prepare_data.py`) into `data/processed/`, tracked by DVC
(`data/processed.dvc`). Every number below comes from `data/processed/manifest.json`
(created 2026-12-13T20:17:55+00:00). Preparation is deterministic: two runs produce byte-identical Parquet files.

## Sources

| Dataset | Hub id | Pinned revision | License (as shown on the dataset card) |
|---|---|---|---|
| FiQA corpus and queries | `BeIR/fiqa` | `979c07a7cb5ccc6ca009792241fa1250b98055dd` | `cc-by-sa-4.0` |
| FiQA relevance judgements | `BeIR/fiqa-qrels` | `252958f2d646e22cab6d0c72dd3f0d5de6d0655a` | `cc-by-sa-4.0` (metadata); the card's "Licensing Information" section says "[Needs More Information]" |
| Sujet-Financial-RAG-FR | `sujet-ai/Sujet-Financial-RAG-FR-Dataset` | `f7989b95124956842c12d02a68f2b1fc804e5d58` | `mit` |

The Sujet card also states that the data comes from public documents and that "its use must respect the
copyright and terms of use of the original sources". It lists 15 French financial reports (2020 to 2024) for the
training set and 2 bank Q1 2024 results (Société Générale, BNP Paribas) for the test set.

## FiQA (English)

FiQA-2018 as packaged by BEIR. The card describes it as "one of the datasets from the Question Answering task
within BEIR, measuring financial article retrieval for a given financial query". Its BEIR table lists 648 test
queries and 2.6 relevant documents per query on average.

| File | Rows | Content |
|---|---:|---|
| `fiqa/corpus.parquet` | 57,638 | `doc_id`, `text` = `title + " " + text`, stripped (38 documents have empty text) |
| `fiqa/queries_test.parquet` | 648 | Evaluation queries: those of the `test` qrels |
| `fiqa/qrels_test.parquet` | 1,706 | `qid`, `doc_id`, `score` (all positives) |
| `fiqa/queries_val.parquet` | 500 | Validation queries: those of the `dev` qrels |
| `fiqa/qrels_val.parquet` | 1,238 | Validation judgements |

- The raw queries file holds 6,648 queries; only test and dev queries are kept here. Test and dev queries do not overlap.
- The qrels repository stores ids as integers; they are converted to strings to match the corpus and queries.
- The Hub dataset viewer names the dev split `validation`; the source file is `dev.tsv`.

## Sujet-Financial-RAG-FR (French)

Question/context pairs generated from French financial documents. The raw data has 28,880 train and 1,209 test
pairs (30,089 in total; the dataset card says 30,009).

| File | Rows | Content |
|---|---:|---|
| `sujet/corpus.parquet` | 1,495 | Unique passages: `doc_id` = first 16 hex chars of sha1(normalised text) |
| `sujet/queries_test.parquet` | 1,209 | All test questions (`qid` = `test-NNNNN`) |
| `sujet/qrels_test.parquet` | 1,209 | One positive passage per test question |
| `sujet/queries_val.parquet` | 1,410 | Train questions whose passage falls in validation |
| `sujet/qrels_val.parquet` | 1,410 | One positive passage per validation question |
| `sujet/train_pairs.parquet` | 27,470 | Remaining train pairs (`qid`, `query`, `doc_id`, `passage`) for fine-tuning |

- Normalisation: Unicode NFC, then every run of whitespace collapsed to one space. Questions are normalised the
  same way. No pair was dropped for an empty question or context.
- The corpus deduplicates all contexts of train and test: 28,594 duplicates removed. Each passage has 20 or 21
  questions (1,435 unique train passages, 60 unique test passages).
- Validation split, grouped by passage: a passage goes to validation if `int(sha1(doc_id), 16) % 100 < 5`
  (`src/fa/data/splits.py`). This gives 70 passages and 1,410 questions. All questions on a passage stay in the
  same split.
- Leakage checks: no test passage appears in the train data, and no validation passage appears in the test data.

## Limits

- The Sujet corpus is small: retrieval runs over 1,495 passages, while the 1,209 test questions point to only 60 of
  them. Scores on it are therefore not comparable with FiQA's 57,638-document corpus.
- Sujet questions are AI-generated (per its card) and may contain errors or biases. The documents date from
  2020 to 2024 and do not reflect current financial situations.
- FiQA has several relevant documents per query (1,706 judgements for 648 test queries); Sujet has exactly one.

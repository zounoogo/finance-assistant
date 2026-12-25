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

# P2 datasets (FinanceBench, Qonto)

Prepared by `uv run poe data-p2` (`pipelines/prepare_p2_data.py`) into `data/processed/{financebench,qonto}/`.
Every number below comes from `data/processed/manifest_p2.json` (created 2026-12-15T08:56:38+00:00).
The manifest is separate from `manifest.json`, which belongs to P1. Nothing in this section is committed
to Git: `data/` is tracked by DVC pointers only, and PDFs and derived chunks are never published
(see [decision 0011](decisions/0011-licenses.md)).

## Sources

| Dataset | Hub id | Pinned revision | License (as shown on the dataset card) |
|---|---|---|---|
| FinanceBench | `PatronusAI/financebench` | `e04404e3a97f69f79c14d42f24981a1c9c3bcd18` | `cc-by-nc-4.0` |
| Qonto FAQ | `ThomasCdnns/qonto-open-qa` | `30d65c880d6c84906a8237ce095c4bc424019489` | `mit` |

The FinanceBench card describes the data as "an open source sample of 150 annotated examples" and says that
the PDFs "can be found" in the GitHub repository `patronus-ai/financebench` (folder `pdfs`). The GitHub API
reports no license for that repository (`license: null`). The Qonto card has no text beyond its metadata
(license, languages, `finance` tag); the repository holds one CSV per language and a global file.

## FinanceBench (English)

| File | Rows | Content |
|---|---:|---|
| `financebench/questions.parquet` | 150 | One row per question, with `split` (`dev` or `test`) and `evidence` (JSON list) |
| `financebench/documents.parquet` | 84 | One row per PDF: `doc_name`, `company`, `doc_link`, `doc_type`, `doc_period` |

- The source is one JSONL file (`financebench_merged.jsonl`), not Parquet. Each question has 1 to 3 evidence items
  (189 in total; 35 questions have 2 or 3). An evidence item has `doc_name`, `evidence_page_num` (an integer),
  `evidence_text` and `evidence_text_full_page`. `evidence_page_num` is stored as given: its 0 or 1 base is settled
  on the PDF text in step 2.3.
- 50 questions have no `question_reasoning` label (`null`).
- **Split**: the 50 `financebench_id` with the smallest `sha1` are dev, the other 100 are test (exact sizes, independent of
  the input order). The 150 questions share 84 documents, so dev and test questions can concern the same report.
- **PDFs** (`data/raw/financebench_pdfs/`, 84 files, 165,519,500 bytes): 71 come from `doc_link`, 13 from the GitHub copy
  pinned at commit `cc39aeb4afdf33909ee1412188bf89035950c2eb`, because the `doc_link` failed (HTTP 404 or 401, unresolvable
  host, or a response that is not a PDF): 4 Adobe, 1 AMD, 2 Foot Locker, 4 Johnson & Johnson, 1 Kraft Heinz, 1 PepsiCo.
  No question is excluded: all 84 documents are present. The spec said to exclude the questions of dead links;
  the GitHub copy made that unnecessary. A file is accepted only if it starts with `%PDF-` and, when the length
  is announced without compression, has exactly that size.

## Qonto (French)

The French file `qonto_faq_data_fr.csv` has columns `Question`, `Answer`, `Link`: 310 rows, no empty field, no
duplicate answer, 310 distinct URLs, all on `help.qonto.com/fr`. All 310 answers read as French (stop-word ratio).

| File | Rows | Content |
|---|---:|---|
| `qonto/corpus.parquet` | 310 | `doc_id`, `text` (the answer only), `url` |
| `qonto/queries_dev.parquet`, `qrels_dev.parquet` | 93 | Questions as queries; one relevant entry each |
| `qonto/queries_test.parquet`, `qrels_test.parquet` | 217 | Same, test |

- **Only the answer is indexed**; the question is the query. The file has no page-title column, so there is no title to add.
- Text is NFC-normalised, zero-width characters are removed and whitespace is collapsed.
- **Split**: the 93 entries (30 %) with the smallest `sha1(url)` are dev, the other 217 are test.
- **Answers are long**: median 2,217 characters, maximum 9,970, 169 of 310 above 2,000. The encoder keeps 512 tokens,
  so the dense index only sees the start of the longest answers (BM25 sees everything). To be measured in step 2.4.
- The ~100 paraphrased questions (`qonto-para`) are generated after checkpoint A, with the LLM client.

## Unanswerable questions

`eval/datasets/unanswerable.yaml`: 20 questions to which the correct behaviour is to refuse
(8 `removed_document`, 6 `off_topic`, 6 `absent_company`). See [decision 0012](decisions/0012-unanswerable-set.md).

## Limits

- 150 FinanceBench questions: confidence intervals are wide.
- Dev and test questions share 84 documents.
- Qonto: 310 entries from one help centre, and one gold entry per question; questions that several articles could answer count as misses.

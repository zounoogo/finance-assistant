# 0004. BM25 stemming for English only

Status: accepted (P1, step 1.3)

## Context

Step 1.3 allows optional stemming with PyStemmer. PyStemmer installs on Windows.
Both variants were measured on validation only (FiQA dev, Sujet val).

| nDCG@10 (validation) | no stemming | stemming |
|---|---:|---:|
| FiQA dev | 0.2315 | 0.2592 |
| Sujet val | 0.7146 | 0.6853 |

## Decision

Stem English (FiQA), do not stem French (Sujet-FR). k1 and b keep the bm25s defaults.

## Consequences

- PyStemmer is a runtime dependency, in addition to the list in `CLAUDE.md`: queries must be tokenised
  exactly as the index was.
- The spec numbers the demo encoder decision `0003`; that number is taken, so it will be `0005`.

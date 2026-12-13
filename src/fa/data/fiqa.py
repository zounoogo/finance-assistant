"""FiQA (BEIR): corpus, test queries for evaluation, dev queries for validation.

Pure Python on lists of records. The BEIR qrels store ids as integers while the corpus and
queries use strings: every id is converted to `str` here.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

Record = dict[str, Any]


@dataclass
class FiqaData:
    corpus: list[Record]  # doc_id, text
    queries_test: list[Record]  # qid, text
    qrels_test: list[Record]  # qid, doc_id, score
    queries_val: list[Record]
    qrels_val: list[Record]
    stats: dict[str, int] = field(default_factory=dict)

    def tables(self) -> dict[str, list[Record]]:
        return {
            "corpus": self.corpus,
            "queries_test": self.queries_test,
            "qrels_test": self.qrels_test,
            "queries_val": self.queries_val,
            "qrels_val": self.qrels_val,
        }


def document_text(title: str | None, text: str | None) -> str:
    """`title + " " + text`, stripped so that an empty title leaves no leading space."""
    return f"{title or ''} {text or ''}".strip()


def _qrels(rows: Iterable[Mapping[str, Any]]) -> list[Record]:
    out = [
        {
            "qid": str(r["query-id"]).strip(),
            "doc_id": str(r["corpus-id"]).strip(),
            "score": int(r["score"]),
        }
        for r in rows
    ]
    return [r for r in out if r["score"] > 0]


def _queries_for(qrels: list[Record], queries: dict[str, str]) -> list[Record]:
    wanted = {r["qid"] for r in qrels}
    missing = wanted - queries.keys()
    if missing:
        raise ValueError(f"{len(missing)} qrels query ids are not in the queries file")
    return [{"qid": qid, "text": text} for qid, text in queries.items() if qid in wanted]


def build_fiqa(
    corpus_rows: Iterable[Mapping[str, Any]],
    query_rows: Iterable[Mapping[str, Any]],
    qrels_test_rows: Iterable[Mapping[str, Any]],
    qrels_dev_rows: Iterable[Mapping[str, Any]],
) -> FiqaData:
    corpus = [
        {"doc_id": str(r["_id"]), "text": document_text(r["title"], r["text"])} for r in corpus_rows
    ]
    corpus_ids = {r["doc_id"] for r in corpus}
    if len(corpus_ids) != len(corpus):
        raise ValueError("duplicate doc ids in the FiQA corpus")
    queries = {str(r["_id"]): r["text"] for r in query_rows}

    qrels_test, qrels_val = _qrels(qrels_test_rows), _qrels(qrels_dev_rows)
    for name, qrels in (("test", qrels_test), ("dev", qrels_val)):
        unknown = {r["doc_id"] for r in qrels} - corpus_ids
        if unknown:
            raise ValueError(f"{len(unknown)} {name} qrels doc ids are not in the corpus")
    queries_test, queries_val = _queries_for(qrels_test, queries), _queries_for(qrels_val, queries)

    stats = {
        "corpus_docs": len(corpus),
        "empty_docs": sum(not r["text"] for r in corpus),
        "queries_total": len(queries),
        "test_queries": len(queries_test),
        "test_qrels": len(qrels_test),
        "val_queries": len(queries_val),
        "val_qrels": len(qrels_val),
        "test_val_query_overlap": len(
            {r["qid"] for r in queries_test} & {r["qid"] for r in queries_val}
        ),
    }
    return FiqaData(corpus, queries_test, qrels_test, queries_val, qrels_val, stats)

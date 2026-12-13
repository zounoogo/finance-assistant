"""Sujet-Financial-RAG-FR: deduplicated corpus, test qrels and a grouped validation split.

Pure Python on lists of records so that it stays testable on tiny fixtures and importable
without pandas.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from fa.data.splits import is_val_passage
from fa.data.text import doc_id, normalize_text

Record = dict[str, Any]


@dataclass
class SujetData:
    corpus: list[Record]  # doc_id, text
    queries_test: list[Record]  # qid, text
    qrels_test: list[Record]  # qid, doc_id, score
    queries_val: list[Record]
    qrels_val: list[Record]
    train_pairs: list[Record]  # qid, query, doc_id, passage
    stats: dict[str, int] = field(default_factory=dict)

    def tables(self) -> dict[str, list[Record]]:
        return {
            "corpus": self.corpus,
            "queries_test": self.queries_test,
            "qrels_test": self.qrels_test,
            "queries_val": self.queries_val,
            "qrels_val": self.qrels_val,
            "train_pairs": self.train_pairs,
        }


def _clean(rows: Iterable[Mapping[str, Any]]) -> tuple[list[tuple[str, str]], int]:
    """Normalise (question, context) pairs and drop those with an empty side."""
    kept: list[tuple[str, str]] = []
    dropped = 0
    for row in rows:
        question = normalize_text(row["question"] or "")
        context = normalize_text(row["context"] or "")
        if question and context:
            kept.append((question, context))
        else:
            dropped += 1
    return kept, dropped


def _add_to_corpus(texts: dict[str, str], text: str) -> str:
    passage_id = doc_id(text)
    existing = texts.setdefault(passage_id, text)
    if existing != text:
        raise ValueError(f"doc_id collision on {passage_id}")
    return passage_id


def build_sujet(
    train_rows: Iterable[Mapping[str, Any]], test_rows: Iterable[Mapping[str, Any]]
) -> SujetData:
    train, dropped_train = _clean(train_rows)
    test, dropped_test = _clean(test_rows)

    texts: dict[str, str] = {}  # insertion order: train first, then test
    train_ids = [_add_to_corpus(texts, context) for _, context in train]
    test_ids = [_add_to_corpus(texts, context) for _, context in test]

    queries_test = [{"qid": f"test-{i:05d}", "text": q} for i, (q, _) in enumerate(test)]
    qrels_test = [
        {"qid": f"test-{i:05d}", "doc_id": pid, "score": 1} for i, pid in enumerate(test_ids)
    ]

    queries_val: list[Record] = []
    qrels_val: list[Record] = []
    train_pairs: list[Record] = []
    for i, ((question, context), pid) in enumerate(zip(train, train_ids, strict=True)):
        qid = f"train-{i:05d}"
        if is_val_passage(pid):
            queries_val.append({"qid": qid, "text": question})
            qrels_val.append({"qid": qid, "doc_id": pid, "score": 1})
        else:
            train_pairs.append({"qid": qid, "query": question, "doc_id": pid, "passage": context})

    unique_train, unique_test = set(train_ids), set(test_ids)
    val_passages = {row["doc_id"] for row in qrels_val}
    stats = {
        "contexts_total": len(train_ids) + len(test_ids),
        "unique_passages": len(texts),
        "duplicates_removed": len(train_ids) + len(test_ids) - len(texts),
        "dropped_empty_train": dropped_train,
        "dropped_empty_test": dropped_test,
        "unique_train_passages": len(unique_train),
        "unique_test_passages": len(unique_test),
        "test_passages_in_train": len(unique_test & unique_train),
        "test_questions_with_passage_in_train": sum(pid in unique_train for pid in test_ids),
        "val_passages": len(val_passages),
        "val_queries": len(queries_val),
        "val_passages_in_test": len(val_passages & unique_test),
        "train_pairs": len(train_pairs),
    }
    corpus = [{"doc_id": pid, "text": text} for pid, text in texts.items()]
    return SujetData(corpus, queries_test, qrels_test, queries_val, qrels_val, train_pairs, stats)

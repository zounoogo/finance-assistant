"""Qonto FAQ (ThomasCdnns/qonto-open-qa, French file): 310 question/answer/URL entries.

Only the ANSWER is indexed. The question is the query, and indexing it with the answer would make
the evaluation trivial (leak). The source has no page title column, so the indexed text is the
normalised answer alone. Pure Python, no pyarrow.
"""

import hashlib
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from fa.data.splits import split_qonto
from fa.data.text import doc_id, normalize_text

_INVISIBLE = dict.fromkeys(map(ord, "​‌‍﻿"))
_FR = frozenset("le la les de des du et en un une pour vous est que qui dans sur au aux ce".split())
_EN = frozenset("the and of to in is for you with your that on are it".split())
_WORD = re.compile(r"[a-zà-ÿ']+")


def clean(text: str) -> str:
    """NFC, zero-width characters removed, whitespace runs (including NBSP) collapsed."""
    return normalize_text(text.translate(_INVISIBLE))


def french_ratio(text: str) -> float:
    """Share of French stop words minus English ones: positive means the text reads as French."""
    words = _WORD.findall(text.lower())
    if not words:
        return 0.0
    return (sum(w in _FR for w in words) - sum(w in _EN for w in words)) / len(words)


def query_id(url: str) -> str:
    return "qonto-" + hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]


@dataclass
class QontoData:
    corpus: list[dict[str, Any]]
    queries: dict[str, list[dict[str, Any]]]  # split -> [{qid, text}]
    qrels: dict[str, list[dict[str, Any]]]  # split -> [{qid, doc_id, score}]
    stats: dict[str, Any] = field(default_factory=dict)

    def tables(self) -> dict[str, list[dict[str, Any]]]:
        tables: dict[str, list[dict[str, Any]]] = {"corpus": self.corpus}
        for split in ("dev", "test"):
            tables[f"queries_{split}"] = self.queries[split]
            tables[f"qrels_{split}"] = self.qrels[split]
        return tables


def build_qonto(rows: Iterable[Mapping[str, str]]) -> QontoData:
    """Entries with an empty field are dropped, then duplicate answers (the first one is kept)."""
    seen_answers: set[str] = set()
    entries, empty, duplicates = [], 0, 0
    for row in rows:
        question, answer, url = clean(row["Question"]), clean(row["Answer"]), row["Link"].strip()
        if not (question and answer and url):
            empty += 1
        elif answer in seen_answers:
            duplicates += 1
        else:
            seen_answers.add(answer)
            entries.append((question, answer, url))
    assert len({url for _, _, url in entries}) == len(entries), "duplicate source URLs"

    splits = split_qonto(url for _, _, url in entries)
    corpus, queries, qrels = [], {"dev": [], "test": []}, {"dev": [], "test": []}
    for question, answer, url in entries:
        did = doc_id(answer)
        corpus.append({"doc_id": did, "text": answer, "url": url})
        split, qid = splits[url], query_id(url)
        queries[split].append({"qid": qid, "text": question})
        qrels[split].append({"qid": qid, "doc_id": did, "score": 1})
    lengths = sorted(len(text) for _, text, _ in entries)
    stats = {
        "entries": len(entries),
        "empty_rows_dropped": empty,
        "duplicate_answers_dropped": duplicates,
        "dev_queries": len(queries["dev"]),
        "test_queries": len(queries["test"]),
        "answer_chars_median": lengths[len(lengths) // 2],
        "answer_chars_max": lengths[-1],
        "answers_over_2000_chars": sum(n > 2000 for n in lengths),
        "french_entries": sum(french_ratio(a) > 0 for _, a, _ in entries),
        "hosts": dict(Counter(url.split("/")[2] for _, _, url in entries)),
    }
    return QontoData(corpus, queries, qrels, stats)

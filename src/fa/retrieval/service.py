"""Search over the built corpora, with the latency of every stage."""

import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from typing import Literal

from fa.retrieval.bm25 import BM25Index
from fa.retrieval.dense import DenseRetriever
from fa.retrieval.filters import doc_mask
from fa.retrieval.hybrid import CANDIDATES, RRF_K, rrf_fuse
from fa.retrieval.store import PassageStore

Mode = Literal["bm25", "dense", "hybrid"]


@dataclass
class CorpusResources:
    bm25: BM25Index
    dense: DenseRetriever
    store: PassageStore
    _row_doc_names: list[str] | None = field(default=None, repr=False)

    def mask(self, include: Collection[str] | None, exclude: Collection[str] | None):
        """Row mask for a document filter, or None when no filter is asked."""
        if include is None and exclude is None:
            return None
        if self._row_doc_names is None:
            self._row_doc_names = self.store.row_doc_names()
        if self._row_doc_names is None:
            raise ValueError("this corpus has no document names: it cannot be filtered")
        return doc_mask(self._row_doc_names, include, exclude)


@dataclass(frozen=True)
class Hit:
    rank: int
    doc_id: str
    score: float
    text: str
    doc_name: str | None = None  # P2 corpora only
    page: int | None = None
    url: str | None = None


@dataclass(frozen=True)
class SearchResult:
    hits: list[Hit]
    latency_ms: dict[str, float]


def _timed[T](latency: dict[str, float], stage: str, call: Callable[[], T]) -> T:
    start = time.perf_counter()
    value = call()
    latency[stage] = (time.perf_counter() - start) * 1000
    return value


class SearchService:
    def __init__(
        self,
        corpora: Mapping[str, CorpusResources],
        rrf_k: int = RRF_K,
        candidates: int = CANDIDATES,
    ) -> None:
        self.corpora = dict(corpora)
        self.rrf_k = rrf_k
        self.candidates = candidates

    def search(
        self,
        q: str,
        corpus: str,
        mode: Mode,
        k: int,
        include_docs: Collection[str] | None = None,
        exclude_docs: Collection[str] | None = None,
    ) -> SearchResult:
        """`include_docs` / `exclude_docs` restrict the search to, or remove, whole documents."""
        resources = self.corpora[corpus]
        mask = resources.mask(include_docs, exclude_docs)
        latency: dict[str, float] = {}
        depth = self.candidates if mode == "hybrid" else k
        rankings = []
        if mode in ("bm25", "hybrid"):
            rankings.append(_timed(latency, "bm25", lambda: resources.bm25.search(q, depth, mask)))
        if mode in ("dense", "hybrid"):
            dense = resources.dense
            vector = _timed(latency, "encode", lambda: dense.encoder.encode_queries([q])[0])
            rankings.append(
                _timed(latency, "dense", lambda: dense.search_vector(vector, depth, mask))
            )
        if mode == "hybrid":
            ranking = _timed(latency, "fusion", lambda: rrf_fuse(rankings, self.rrf_k))[:k]
        else:
            ranking = rankings[0][:k]
        texts = _timed(latency, "texts", lambda: resources.store.texts([d for d, _ in ranking]))
        latency["total"] = sum(latency.values())
        extra = resources.store.metadata([d for d, _ in ranking])
        hits = [
            Hit(i, d, score, texts[d], **extra.get(d, {}))
            for i, (d, score) in enumerate(ranking, start=1)
        ]
        return SearchResult(hits, latency)

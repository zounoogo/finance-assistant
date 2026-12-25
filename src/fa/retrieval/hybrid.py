"""Reciprocal rank fusion: score(d) = sum over rankings s of 1 / (k + rank_s(d))."""

from collections.abc import Sequence

Ranking = list[tuple[str, float]]

RRF_K = 60
CANDIDATES = 100


def rrf_fuse(rankings: Sequence[Ranking], k: int = RRF_K) -> Ranking:
    """Fuse rankings (ranks start at 1). Equal scores are ordered by doc_id."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class HybridRetriever:
    def __init__(self, sparse, dense, k: int = RRF_K, candidates: int = CANDIDATES) -> None:
        self.sparse = sparse
        self.dense = dense
        self.k = k
        self.candidates = candidates

    def search(self, query: str, k: int, mask=None) -> Ranking:
        """RRF of both rankings; `mask` (True = allowed row) filters each of them before ranking."""
        extra = () if mask is None else (mask,)
        rankings = [r.search(query, self.candidates, *extra) for r in (self.sparse, self.dense)]
        return rrf_fuse(rankings, self.k)[:k]

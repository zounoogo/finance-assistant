import numpy as np
import pytest

from fa.retrieval.rerank import FakeReranker, RerankedSearch, rerank

TEXTS = {
    "a": "the cash flow statement of 2018",
    "b": "dividends paid to shareholders",
    "c": "cash and cash equivalents at end of period",
    "d": "unrelated text about marketing",
}
FIRST_STAGE = [("b", 0.9), ("d", 0.8), ("c", 0.7), ("a", 0.6)]


def test_fake_reranker_scores_have_shape_n() -> None:
    scores = FakeReranker().score("cash flow 2018", [TEXTS[i] for i in "abcd"])
    assert scores.shape == (4,)
    assert scores.tolist() == [3.0, 0.0, 1.0, 0.0]


def test_rerank_sorts_by_score_and_keeps_the_candidates_only() -> None:
    out = rerank("cash flow 2018", FIRST_STAGE, TEXTS, FakeReranker(), top_n_in=4)
    assert [d for d, _ in out] == ["a", "c", "b", "d"]  # b and d tie: first-stage order is kept
    top5 = rerank("cash flow 2018", FIRST_STAGE, TEXTS, FakeReranker(), top_n_in=2)
    assert {d for d, _ in top5} == {"b", "d"}  # only the first two candidates are rescored


def test_rerank_handles_empty_and_checks_the_shape() -> None:
    assert rerank("q", [], TEXTS, FakeReranker(), top_n_in=10) == []

    class Broken:
        name = "broken"

        def score(self, query, passages):
            return np.zeros(len(passages) + 1)

    with pytest.raises(ValueError, match="shape"):
        rerank("q", FIRST_STAGE, TEXTS, Broken(), top_n_in=4)


def test_rerank_is_deterministic() -> None:
    runs = [rerank("cash", FIRST_STAGE, TEXTS, FakeReranker(), 4) for _ in range(3)]
    assert runs[0] == runs[1] == runs[2]


def test_reranked_search_keeps_the_tail_and_times_the_rerank():
    texts = {"a": "tax", "b": "cash flow statement", "c": "cash", "d": "other"}

    def first(query, mask):
        return [("a", 3.0), ("b", 2.0), ("c", 1.0), ("d", 0.5)]

    search = RerankedSearch(first, texts, FakeReranker(), top_n_in=3)
    ranking = search("cash flow", None)
    assert [doc for doc, _ in ranking] == ["b", "c", "a", "d"]  # top 3 reranked, then the tail
    assert len(search.rerank_ms) == 1

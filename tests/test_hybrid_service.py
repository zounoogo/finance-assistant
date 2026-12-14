from pathlib import Path

import numpy as np
import pytest

from fa.retrieval.bm25 import BM25Index, BM25Tokenizer
from fa.retrieval.dense import DenseRetriever, build_index
from fa.retrieval.hybrid import HybridRetriever, rrf_fuse
from fa.retrieval.service import CorpusResources, SearchService
from fa.retrieval.store import PassageStore, write_passages


def test_rrf_scores_by_hand_with_a_document_in_one_list_only() -> None:
    fused = rrf_fuse([[("a", 9.0), ("b", 1.0)], [("b", 0.9), ("c", 0.1)]], k=60)
    assert [d for d, _ in fused] == ["b", "a", "c"]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1][1] == pytest.approx(1 / 61)
    assert fused[2][1] == pytest.approx(1 / 62)


def test_rrf_ties_are_ordered_by_doc_id() -> None:
    assert [d for d, _ in rrf_fuse([[("z", 1.0)], [("a", 1.0)]])] == ["a", "z"]


def test_hybrid_asks_both_retrievers_for_the_candidates() -> None:
    class Fake:
        def __init__(self) -> None:
            self.k = None

        def search(self, query, k):
            self.k = k
            return [("a", 1.0), ("b", 0.5)]

    sparse, dense = Fake(), Fake()
    assert len(HybridRetriever(sparse, dense).search("q", 1)) == 1
    assert sparse.k == dense.k == 100


class OneHotEncoder:
    def encode_queries(self, texts):
        return np.array([[0, 1, 0]], dtype=np.float32)


@pytest.mark.parametrize(
    ("mode", "stages"),
    [
        ("bm25", {"bm25"}),
        ("dense", {"encode", "dense"}),
        ("hybrid", {"bm25", "encode", "dense", "fusion"}),
    ],
)
def test_search_service_returns_texts_and_stage_latencies(tmp_path: Path, mode, stages) -> None:
    ids, texts = ["d1", "d2", "d3"], ["les taux montent", "dividende versé", "chiffre en baisse"]
    write_passages(tmp_path / "p.sqlite", ids, texts)
    store = PassageStore(tmp_path / "p.sqlite")
    resources = CorpusResources(
        bm25=BM25Index.build(ids, texts, BM25Tokenizer("fr", stemming=False)),
        dense=DenseRetriever(
            OneHotEncoder(), build_index(np.eye(3, dtype=np.float32), "flat"), ids
        ),
        store=store,
    )
    result = SearchService({"sujet": resources}).search("dividende", "sujet", mode, 2)

    assert result.hits[0].doc_id == "d2" and result.hits[0].text == "dividende versé"
    assert [h.rank for h in result.hits] == list(range(1, len(result.hits) + 1))
    assert set(result.latency_ms) == stages | {"texts", "total"}
    store.close()

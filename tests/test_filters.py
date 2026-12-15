from pathlib import Path

import numpy as np
import pytest

from fa.retrieval.bm25 import BM25Index, BM25Tokenizer
from fa.retrieval.dense import DenseRetriever, build_index
from fa.retrieval.filters import doc_mask
from fa.retrieval.hybrid import HybridRetriever
from fa.retrieval.service import CorpusResources, SearchService
from fa.retrieval.store import PassageStore, write_passages

# Four chunks of two reports: every one of them mentions "revenue".
IDS = ["a1", "a2", "b1", "b2"]
TEXTS = [
    "revenue grew in the first report",
    "revenue and margin of the first report",
    "revenue fell in the second report",
    "revenue outlook of the second report",
]
DOCS = ["REPORT_A", "REPORT_A", "REPORT_B", "REPORT_B"]
PAGES = [0, 1, 0, 1]


class FixedEncoder:
    def encode_queries(self, texts):
        return np.array([[1.0, 0.0]], dtype=np.float32)


def _vectors() -> np.ndarray:
    vectors = np.array([[1.0, 0.0], [0.9, 0.1], [0.8, 0.2], [0.7, 0.3]], dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _bm25() -> BM25Index:
    return BM25Index.build(IDS, TEXTS, BM25Tokenizer("en", False))


def test_doc_mask_include_exclude_and_both() -> None:
    assert doc_mask(DOCS, include={"REPORT_B"}).tolist() == [False, False, True, True]
    assert doc_mask(DOCS, exclude={"REPORT_B"}).tolist() == [True, True, False, False]
    assert doc_mask(DOCS, include={"REPORT_A", "REPORT_B"}, exclude={"REPORT_A"}).tolist() == [
        False,
        False,
        True,
        True,
    ]
    assert doc_mask(DOCS).all()
    assert doc_mask([], include={"x"}).shape == (0,)


def test_bm25_mask_is_applied_before_ranking() -> None:
    index = _bm25()
    unmasked = [d for d, _ in index.search("revenue", 4)]
    assert set(unmasked) == set(IDS)
    only_b = [d for d, _ in index.search("revenue", 4, doc_mask(DOCS, include={"REPORT_B"}))]
    assert set(only_b) == {"b1", "b2"}
    # k=2 still fills with allowed rows: a post-filter of the top 2 would have returned nothing
    top2 = index.search("revenue first", 2, doc_mask(DOCS, exclude={"REPORT_A"}))
    assert {d for d, _ in top2} == {"b1", "b2"}


@pytest.mark.parametrize("index_type", ["flat", "sq8"])
def test_dense_mask_is_applied_before_ranking(index_type: str) -> None:
    vectors = _vectors()
    if index_type == "sq8":  # the scalar quantizer needs training data
        vectors = np.vstack([vectors] * 30)  # 120 vectors
        ids = [f"{i}-{IDS[i % 4]}" for i in range(len(vectors))]
        names = [DOCS[i % 4] for i in range(len(vectors))]
    else:
        ids, names = IDS, DOCS
    retriever = DenseRetriever(FixedEncoder(), build_index(vectors, index_type), ids)
    mask = doc_mask(names, include={"REPORT_B"})
    hits = retriever.search("q", 3, mask)
    assert hits and all(d.endswith(("b1", "b2")) or d in {"b1", "b2"} for d, _ in hits)
    assert len(retriever.search("q", 3)) == 3  # no mask: unchanged
    best_unfiltered = retriever.search("q", 1)[0][0]
    assert best_unfiltered.endswith("a1") or best_unfiltered == "a1"  # the best row is in REPORT_A


def test_hybrid_passes_the_mask_to_both_retrievers() -> None:
    dense = DenseRetriever(FixedEncoder(), build_index(_vectors(), "flat"), IDS)
    hybrid = HybridRetriever(_bm25(), dense)
    mask = doc_mask(DOCS, exclude={"REPORT_A"})
    assert {d for d, _ in hybrid.search("revenue", 4, mask)} == {"b1", "b2"}
    assert {d for d, _ in hybrid.search("revenue", 4)} == set(IDS)


def _resources(tmp_path: Path, with_metadata: bool) -> CorpusResources:
    store_path = tmp_path / "passages.sqlite"
    meta = {"doc_name": DOCS, "page": PAGES, "url": [f"https://x/{d}" for d in DOCS]}
    write_passages(store_path, IDS, TEXTS, meta if with_metadata else None)
    store = PassageStore(store_path)
    dense = DenseRetriever(FixedEncoder(), build_index(_vectors(), "flat"), store.doc_ids())
    return CorpusResources(_bm25(), dense, store)


def test_service_returns_metadata_and_filters_by_document(tmp_path: Path) -> None:
    service = SearchService({"fb": _resources(tmp_path, True)})
    result = service.search("revenue", "fb", "hybrid", 4)
    assert {h.doc_name for h in result.hits} == {"REPORT_A", "REPORT_B"}
    assert all(h.page in (0, 1) and h.url.startswith("https://x/") for h in result.hits)
    given = service.search("revenue", "fb", "hybrid", 4, include_docs={"REPORT_B"})
    assert {h.doc_name for h in given.hits} == {"REPORT_B"}
    removed = service.search("revenue", "fb", "bm25", 4, exclude_docs={"REPORT_B"})
    assert {h.doc_id for h in removed.hits} == {"a1", "a2"}


def test_v01_store_keeps_working_without_metadata(tmp_path: Path) -> None:
    service = SearchService({"old": _resources(tmp_path, False)})
    result = service.search("revenue", "old", "bm25", 2)
    assert len(result.hits) == 2
    assert all(h.doc_name is None and h.page is None and h.url is None for h in result.hits)
    with pytest.raises(ValueError, match="cannot be filtered"):
        service.search("revenue", "old", "bm25", 2, include_docs={"REPORT_A"})


def test_write_passages_validates_metadata(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown metadata"):
        write_passages(tmp_path / "x.sqlite", ["a"], ["t"], {"colour": ["red"]})
    with pytest.raises(ValueError, match="1 values"):
        write_passages(tmp_path / "x.sqlite", ["a", "b"], ["t", "u"], {"page": [1]})
    path = tmp_path / "y.sqlite"
    write_passages(path, ["a"], ["t"], {"page": [3]})
    store = PassageStore(path)
    assert store.metadata(["a"]) == {"a": {"page": 3}}
    assert store.row_doc_names() is None

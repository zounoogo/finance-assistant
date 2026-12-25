"""Exact or int8 (SQ8) inner-product search with FAISS over L2-normalised embeddings.

Shapes: E is N x d, a query q is 1 x d, and the scores q . E^T are 1 x N.
"""

from pathlib import Path
from typing import Literal

import faiss
import numpy as np

from fa.retrieval.encoder import Encoder

IndexType = Literal["flat", "sq8"]


def build_index(embeddings: np.ndarray, index_type: IndexType) -> faiss.Index:
    dim = embeddings.shape[1]
    if index_type == "flat":
        index = faiss.IndexFlatIP(dim)
    else:
        index = faiss.IndexScalarQuantizer(
            dim, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT
        )
        index.train(embeddings)
    index.add(embeddings)
    return index


def save_index(index: faiss.Index, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))


def load_index(path: Path) -> faiss.Index:
    return faiss.read_index(str(path))


class DenseRetriever:
    def __init__(self, encoder: Encoder, index: faiss.Index, doc_ids: list[str]) -> None:
        if index.ntotal != len(doc_ids):
            raise ValueError(f"index has {index.ntotal} vectors for {len(doc_ids)} documents")
        self.encoder = encoder
        self.index = index
        self.doc_ids = doc_ids

    def search_vector(
        self, query: np.ndarray, k: int, mask: np.ndarray | None = None
    ) -> list[tuple[str, float]]:
        """Top `k` rows by inner product; `mask` (True = allowed) filters before ranking."""
        params = None
        if mask is not None:
            params = faiss.SearchParameters()
            params.sel = faiss.IDSelectorBatch(np.flatnonzero(mask).astype(np.int64))
        scores, rows = self.index.search(
            query.reshape(1, -1), min(k, self.index.ntotal), params=params
        )
        return [
            (self.doc_ids[row], float(score))
            for row, score in zip(rows[0], scores[0], strict=True)
            if row >= 0
        ]

    def search(self, query: str, k: int, mask: np.ndarray | None = None) -> list[tuple[str, float]]:
        return self.search_vector(self.encoder.encode_queries([query])[0], k, mask)

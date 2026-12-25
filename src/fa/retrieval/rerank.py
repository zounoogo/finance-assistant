"""Cross-encoder reranking: score every (question, passage) pair, keep the best.

A cross-encoder reads the question and one passage together and outputs one logit: `n` pairs give
a vector of shape `(n,)`. The cost grows linearly with the number of candidates (`top_n_in`).

`STReranker` (profile local) needs sentence-transformers and is imported lazily; the ONNX reranker
of the demo profile is added in step 2.11. `FakeReranker` serves the tests.
"""

import re
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Protocol

import numpy as np

Ranking = list[tuple[str, float]]


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        """One relevance logit per passage, shape ``(len(passages),)``."""
        ...


class STReranker:
    """sentence-transformers `CrossEncoder`, logits returned as they are (no sigmoid)."""

    def __init__(
        self,
        model_name: str,
        max_length: int = 512,
        revision: str | None = None,
        batch_size: int = 16,
    ) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        self.name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.model = CrossEncoder(
            model_name,
            max_length=max_length,
            revision=revision,
            device="cpu",
            activation_fn=torch.nn.Identity(),
        )
        self.truncated = 0  # pairs longer than max_length (cut by the model) since the creation
        self.pairs = 0

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        if not passages:
            return np.zeros(0, dtype=np.float32)
        pairs = [(query, passage) for passage in passages]
        self._count_truncated(query, passages)
        scores = self.model.predict(
            pairs, batch_size=self.batch_size, show_progress_bar=False, convert_to_numpy=True
        )
        return np.asarray(scores, dtype=np.float32).reshape(len(passages))

    def _count_truncated(self, query: str, passages: Sequence[str]) -> None:
        tokenizer = self.model.tokenizer
        lengths = tokenizer([query] * len(passages), list(passages), truncation=False)["input_ids"]
        self.pairs += len(passages)
        self.truncated += sum(len(ids) > self.max_length for ids in lengths)


class FakeReranker:
    """Deterministic scores for tests: the number of query words found in the passage."""

    name = "fake"

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        wanted = set(re.findall(r"\w+", query.lower()))
        return np.array(
            [len(wanted & set(re.findall(r"\w+", p.lower()))) for p in passages], dtype=np.float32
        )


def rerank(
    query: str,
    ranking: Ranking,
    texts: Mapping[str, str],
    reranker: Reranker,
    top_n_in: int,
) -> Ranking:
    """Rescore the first `top_n_in` candidates of `ranking` and sort them by decreasing score.

    Ties keep the order of the first-stage ranking (stable sort), then the rest of the candidates
    is dropped: the caller keeps `top_k_out` of what is returned.
    """
    candidates = ranking[:top_n_in]
    if not candidates:
        return []
    scores = reranker.score(query, [texts[doc_id] for doc_id, _ in candidates])
    if scores.shape != (len(candidates),):
        raise ValueError(f"reranker returned shape {scores.shape} for {len(candidates)} pairs")
    order = np.argsort(-scores, kind="stable")
    return [(candidates[i][0], float(scores[i])) for i in order]


class RerankedSearch:
    """First-stage search followed by a rerank of its top `top_n_in`, as a search function.

    The result is the reranked candidates, then the rest of the first-stage ranking in its own
    order, so that metrics at depth 10, 20 or 100 stay defined. The pipeline keeps `top_k_out`
    of the front. `rerank_ms` holds the time of each rerank call (first stage excluded).
    """

    def __init__(
        self,
        first_stage: Callable[[str, np.ndarray | None], Ranking],
        texts: Mapping[str, str],
        reranker: Reranker,
        top_n_in: int,
    ) -> None:
        self.first_stage, self.texts = first_stage, texts
        self.reranker, self.top_n_in = reranker, top_n_in
        self.rerank_ms: list[float] = []

    def __call__(self, query: str, mask: np.ndarray | None = None) -> Ranking:
        ranking = list(self.first_stage(query, mask))
        start = time.perf_counter()
        front = rerank(query, ranking, self.texts, self.reranker, self.top_n_in)
        self.rerank_ms.append((time.perf_counter() - start) * 1000)
        return front + ranking[self.top_n_in :]

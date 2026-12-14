"""sentence-transformers encoder (profile "local"). torch is imported only when it is built."""

from typing import Any

import numpy as np

from fa.retrieval.encoder import prefixes_for


class STEncoder:
    def __init__(
        self,
        model_name: str,
        max_length: int = 512,
        revision: str | None = None,
        batch_size: int = 32,
        model: Any = None,
    ) -> None:
        if model is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name, revision=revision, device="cpu")
            model.max_seq_length = min(max_length, model.max_seq_length or max_length)
        self.model = model
        self.prefixes = prefixes_for(model_name)
        self.batch_size = batch_size

    def _encode(self, texts: list[str], kind: str) -> np.ndarray:
        vectors = self.model.encode(
            [self.prefixes[kind] + t for t in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, "query")

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, "passage")

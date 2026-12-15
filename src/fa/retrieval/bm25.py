"""BM25 index over a corpus, built with bm25s and saved to disk.

Indexing and querying go through the same `BM25Tokenizer`, whose settings are saved with the index.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import bm25s
import numpy as np
import Stemmer

_STOPWORDS = {"en": "english", "fr": "french"}
_STEMMERS = {"en": "english", "fr": "french"}
_DOC_IDS = "doc_ids.json"
_TOKENIZER = "tokenizer.json"


@dataclass(frozen=True)
class BM25Tokenizer:
    language: str
    stemming: bool

    def __call__(self, texts: list[str]) -> list[list[str]]:
        stemmer = Stemmer.Stemmer(_STEMMERS[self.language]) if self.stemming else None
        return bm25s.tokenize(
            texts,
            lower=True,
            stopwords=_STOPWORDS[self.language],
            stemmer=stemmer,
            return_ids=False,
            show_progress=False,
        )


class BM25Index:
    def __init__(self, model: bm25s.BM25, doc_ids: list[str], tokenizer: BM25Tokenizer) -> None:
        self._model = model
        self.doc_ids = doc_ids
        self.tokenizer = tokenizer

    @classmethod
    def build(cls, doc_ids: list[str], texts: list[str], tokenizer: BM25Tokenizer) -> "BM25Index":
        model = bm25s.BM25()
        model.index(tokenizer(texts), show_progress=False)
        return cls(model, list(doc_ids), tokenizer)

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self._model.save(folder, show_progress=False)
        (folder / _DOC_IDS).write_text(json.dumps(self.doc_ids), encoding="utf-8")
        (folder / _TOKENIZER).write_text(json.dumps(asdict(self.tokenizer)), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path, mmap: bool = False) -> "BM25Index":
        model = bm25s.BM25.load(folder, mmap=mmap, show_progress=False)
        doc_ids = json.loads((folder / _DOC_IDS).read_text(encoding="utf-8"))
        tokenizer = BM25Tokenizer(**json.loads((folder / _TOKENIZER).read_text(encoding="utf-8")))
        return cls(model, doc_ids, tokenizer)

    def search(self, query: str, k: int, mask: np.ndarray | None = None) -> list[tuple[str, float]]:
        """Top `k` documents with a positive score (a query with no known term returns nothing).

        `mask` (one boolean per row, True = allowed) removes the other rows before ranking.
        """
        tokens = [t for t in self.tokenizer([query])[0] if t in self._model.vocab_dict]
        if not tokens:
            return []
        weights = None if mask is None else mask.astype(np.float32)
        rows, scores = self._model.retrieve(
            [tokens], k=min(k, len(self.doc_ids)), show_progress=False, weight_mask=weights
        )
        return [
            (self.doc_ids[int(row)], float(score))
            for row, score in zip(rows[0], scores[0], strict=True)
            if score > 0
        ]

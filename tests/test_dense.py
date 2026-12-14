from pathlib import Path

import numpy as np
import pytest

from fa.retrieval.dense import DenseRetriever, build_index, load_index, save_index
from fa.retrieval.embeddings import encode_corpus
from fa.retrieval.encoder_st import STEncoder
from fa.retrieval.store import PassageStore, write_passages


class RecordingModel:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def encode(self, texts, **kwargs):
        assert kwargs["normalize_embeddings"] is True
        self.seen += texts
        return np.ones((len(texts), 4), dtype=np.float32) / 2


def test_e5_prefixes_are_added() -> None:
    model = RecordingModel()
    encoder = STEncoder("intfloat/multilingual-e5-small", model=model)
    encoder.encode_queries(["taux"])
    encoder.encode_passages(["texte"])
    assert model.seen == ["query: taux", "passage: texte"]


def test_other_models_get_no_prefix() -> None:
    model = RecordingModel()
    STEncoder("sujet-ai/Marsilia-Embeddings-FR-Base", model=model).encode_queries(["taux"])
    assert model.seen == ["taux"]


def test_encode_corpus_resumes_and_detects_stale_chunks(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def encode(batch: list[str]) -> np.ndarray:
        calls.append(batch)
        return np.array([[float(len(t))] for t in batch])

    texts = ["a", "bb", "ccc"]
    first = encode_corpus(texts, encode, tmp_path / "c", "m", chunk_size=2)
    (tmp_path / "c" / "chunk_00001.npy").unlink()  # interrupted before the last chunk
    calls.clear()
    again = encode_corpus(texts, encode, tmp_path / "c", "m", chunk_size=2)
    assert calls == [["ccc"]] and np.array_equal(first, again) and again.dtype == np.float32

    calls.clear()
    encode_corpus(["a", "bb", "dddd"], encode, tmp_path / "c", "m", chunk_size=2)
    assert calls == [["a", "bb"], ["dddd"]]


@pytest.mark.parametrize("index_type", ["flat", "sq8"])
def test_index_ranks_by_inner_product_after_reload(tmp_path: Path, index_type: str) -> None:
    embeddings = np.eye(4, dtype=np.float32)
    save_index(build_index(embeddings, index_type), tmp_path / "i.faiss")
    retriever = DenseRetriever(None, load_index(tmp_path / "i.faiss"), ["a", "b", "c", "d"])
    assert retriever.search_vector(embeddings[2], 1)[0][0] == "c"
    with pytest.raises(ValueError):
        DenseRetriever(None, build_index(embeddings, "flat"), ["a"])


def test_passage_store_is_read_only(tmp_path: Path) -> None:
    path = tmp_path / "p.sqlite"
    write_passages(path, ["x", "y"], ["été", "hiver"])
    store = PassageStore(path)
    assert store.doc_ids() == ["x", "y"]
    assert store.texts(["y"]) == {"y": "hiver"}
    with pytest.raises(Exception, match="readonly"):
        store._connection.execute("DELETE FROM passages")
    store.close()

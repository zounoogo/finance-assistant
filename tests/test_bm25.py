from pathlib import Path

from fa.retrieval.bm25 import BM25Index, BM25Tokenizer

DOCS = ["d1", "d2", "d3"]
TEXTS = ["Les taux d'intérêt montent", "Le chiffre d'affaires baisse", "Dividende versé"]


def test_tokenizer_drops_french_stopwords_and_stems() -> None:
    plain = BM25Tokenizer("fr", stemming=False)(["Les taux de la banque"])[0]
    assert "les" not in plain and "taux" in plain and "banque" in plain
    assert BM25Tokenizer("en", stemming=True)(["rates rate"])[0] == ["rate", "rate"]


def test_search_and_reload_give_identical_results(tmp_path: Path) -> None:
    index = BM25Index.build(DOCS, TEXTS, BM25Tokenizer("fr", stemming=True))
    index.save(tmp_path)
    loaded = BM25Index.load(tmp_path)

    assert loaded.tokenizer == index.tokenizer
    assert loaded.search("taux d'intérêt", 2) == index.search("taux d'intérêt", 2)
    assert loaded.search("taux d'intérêt", 2)[0][0] == "d1"
    assert loaded.search("xylophone", 2) == []

import unicodedata

import pytest

from fa.data.fiqa import build_fiqa, document_text
from fa.data.splits import is_val_passage
from fa.data.sujet import build_sujet
from fa.data.text import doc_id, normalize_text

# --- normalisation -------------------------------------------------------------------------------


def test_normalize_text_nfc_and_whitespace() -> None:
    decomposed = unicodedata.normalize("NFD", "Société générale")
    assert decomposed != "Société générale"
    assert normalize_text(f"  {decomposed}\n\t a  b  ") == "Société générale a b"


def test_doc_id_is_stable_and_16_hex() -> None:
    a = doc_id(normalize_text("Le  taux\nd'intérêt"))
    b = doc_id(normalize_text(unicodedata.normalize("NFD", "Le taux d'intérêt ")))
    assert a == b
    assert len(a) == 16 and int(a, 16) >= 0
    assert doc_id("abc") == "a9993e364706816a"  # sha1("abc") prefix


# --- grouped validation split --------------------------------------------------------------------


def test_is_val_passage_is_deterministic_and_close_to_5_percent() -> None:
    ids = [doc_id(f"passage {i}") for i in range(4000)]
    flags = [is_val_passage(i) for i in ids]
    assert flags == [is_val_passage(i) for i in ids]
    assert 0.03 < sum(flags) / len(flags) < 0.07
    assert not any(is_val_passage(i, val_percent=0) for i in ids)
    assert all(is_val_passage(i, val_percent=100) for i in ids)


def _find_contexts(want_val: bool, n: int) -> list[str]:
    found, i = [], 0
    while len(found) < n:
        text = f"Contexte numéro {i}"
        if is_val_passage(doc_id(text)) == want_val:
            found.append(text)
        i += 1
    return found


def test_sujet_dedup_test_qrels_and_grouped_split() -> None:
    (val_ctx,) = _find_contexts(True, 1)
    train_ctx_a, train_ctx_b = _find_contexts(False, 2)
    nfd_a = unicodedata.normalize("NFD", f"  {train_ctx_a}  ")
    train = [
        {"question": "q1", "context": train_ctx_a},
        {"question": "q2", "context": nfd_a},  # duplicate of train_ctx_a after normalisation
        {"question": "q3", "context": val_ctx},
        {"question": "q4", "context": f"{val_ctx}\n"},  # same val passage: same split
        {"question": "", "context": train_ctx_b},  # empty question: dropped
    ]
    test = [
        {"question": "t1", "context": train_ctx_a},  # test passage already in train
        {"question": "t2", "context": "Un passage seulement dans le test"},
    ]
    data = build_sujet(train, test)

    assert len(data.corpus) == 3
    assert len({r["doc_id"] for r in data.corpus}) == 3
    assert data.stats["contexts_total"] == 6
    assert data.stats["duplicates_removed"] == 3
    assert data.stats["dropped_empty_train"] == 1
    assert data.stats["test_passages_in_train"] == 1

    assert [r["qid"] for r in data.queries_test] == ["test-00000", "test-00001"]
    assert len(data.qrels_test) == 2 and all(r["score"] == 1 for r in data.qrels_test)
    corpus_ids = {r["doc_id"] for r in data.corpus}
    assert {r["doc_id"] for r in data.qrels_test} <= corpus_ids

    # both questions on the val passage are in val, none of them in train pairs
    val_id = doc_id(normalize_text(val_ctx))
    assert {r["doc_id"] for r in data.qrels_val} == {val_id}
    assert [r["text"] for r in data.queries_val] == ["q3", "q4"]
    assert val_id not in {r["doc_id"] for r in data.train_pairs}
    assert [r["query"] for r in data.train_pairs] == ["q1", "q2"]
    assert data.stats["val_passages"] == 1 and data.stats["val_queries"] == 2


def test_sujet_no_passage_is_in_both_train_pairs_and_val() -> None:
    contexts = [f"Passage {i}" for i in range(300)]
    train = [
        {"question": f"q{i}-{k}", "context": c} for i, c in enumerate(contexts) for k in range(2)
    ]
    data = build_sujet(train, [])
    train_ids = {r["doc_id"] for r in data.train_pairs}
    val_ids = {r["doc_id"] for r in data.qrels_val}
    assert val_ids and not (train_ids & val_ids)
    assert len(data.train_pairs) + len(data.queries_val) == 600


# --- FiQA ----------------------------------------------------------------------------------------


def test_document_text_handles_empty_title() -> None:
    assert document_text("", "Body") == "Body"
    assert document_text(None, "Body") == "Body"
    assert document_text("Title", "Body") == "Title Body"


def test_build_fiqa_casts_ids_and_splits_queries() -> None:
    corpus = [
        {"_id": "10", "title": "", "text": "doc ten"},
        {"_id": "11", "title": "T", "text": "doc eleven"},
    ]
    queries = [
        {"_id": "1", "text": "q one"},
        {"_id": "2", "text": "q two"},
        {"_id": "3", "text": "q3"},
    ]
    qrels_test = [{"query-id": 1, "corpus-id": 10, "score": 1}]
    qrels_dev = [{"query-id": "2", "corpus-id": "11", "score": "1"}]
    data = build_fiqa(corpus, queries, qrels_test, qrels_dev)

    assert data.corpus[1] == {"doc_id": "11", "text": "T doc eleven"}
    assert data.qrels_test == [{"qid": "1", "doc_id": "10", "score": 1}]
    assert data.queries_test == [{"qid": "1", "text": "q one"}]
    assert data.queries_val == [{"qid": "2", "text": "q two"}]
    assert data.stats["test_val_query_overlap"] == 0


def test_build_fiqa_rejects_unknown_doc_id() -> None:
    corpus = [{"_id": "10", "title": "", "text": "doc"}]
    queries = [{"_id": "1", "text": "q"}]
    with pytest.raises(ValueError, match="not in the corpus"):
        build_fiqa(corpus, queries, [{"query-id": 1, "corpus-id": 99, "score": 1}], [])

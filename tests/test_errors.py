from fa.evaluation.errors import categorise, distribution, is_failure
from pipelines.error_analysis import classify, manual_labels
from pipelines.rag_eval import Case


def row(case_id: str = "c", **extra: object) -> dict:
    base = {
        "case_id": case_id,
        "corpus": "financebench",
        "kind": "answerable",
        "question": "q",
        "reference": "r",
        "answer": "a",
        "verdict": "incorrect",
        "refused": False,
        "grounded": True,
        "page_hit": True,
        "passages": [],
    }
    return {**base, **extra}


def test_failures_are_wrong_refused_or_answered_without_an_answer() -> None:
    assert is_failure(row())
    assert is_failure(row(verdict=None, refused=True))
    assert not is_failure(row(verdict="correct"))
    assert not is_failure(row(corpus="sujet", verdict=None))  # not judged
    assert not is_failure(row(kind="off_topic", verdict=None, refused=True))
    assert is_failure(row(kind="off_topic"))


def test_the_rules_give_one_category_each() -> None:
    assert categorise(row(), False, None, False) == "retrieval_miss"
    assert categorise(row(refused=True), True, None, False) == "unjustified_refusal"
    assert categorise(row(), True, "Numerical reasoning", True) == "calculation"
    assert categorise(row(), True, "Information extraction", True) == "misread"
    assert categorise(row(grounded=False), True, None, False) == "misread"
    assert categorise(row(), True, None, False) == "other"
    assert categorise(row(kind="off_topic"), None, None, False) == "other"


def test_qonto_context_comes_from_the_gold_passages_and_manual_labels_win(tmp_path) -> None:
    case = Case("c", "qonto", "answerable", "q", "r", gold_ids=("g",))
    rows = [row(corpus="qonto", page_hit=None, passages=["x"])]
    assert classify(rows, [], {"c": case}, {}, {})[0]["category_auto"] == "retrieval_miss"
    path = tmp_path / "errors.csv"
    path.write_text("case_id,category_manual\nc,misread\n", encoding="utf-8")
    assert classify(rows, [], {"c": case}, {}, manual_labels(path))[0]["category_manual"] == (
        "misread"
    )
    assert distribution(["misread", "other"])["misread"] == {"count": 1, "share": 0.5}

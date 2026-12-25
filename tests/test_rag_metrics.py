import pytest

from fa.evaluation.rag_metrics import (
    chunk_to_pages,
    doc_hit,
    evaluate_pages,
    gold_pages,
    page_hit,
    page_recall,
)

A3, A4, B1 = ("A", 3), ("A", 4), ("B", 1)


def test_page_hit_counts_chunks_not_pages() -> None:
    ranked = [B1, B1, A4, A3]  # four chunks, two from the same page
    assert page_hit(ranked, {A3}, 3) == 0.0
    assert page_hit(ranked, {A3}, 4) == 1.0
    assert page_hit(ranked, {A3, A4}, 3) == 1.0
    assert page_hit([], {A3}, 5) == 0.0


def test_page_recall_is_the_share_of_gold_pages_found() -> None:
    ranked = [A3, B1, A4]
    assert page_recall(ranked, {A3, A4}, 1) == 0.5
    assert page_recall(ranked, {A3, A4}, 3) == 1.0
    assert page_recall(ranked, {("C", 9)}, 3) == 0.0
    assert page_recall(ranked, set(), 3) == 0.0


def test_doc_hit_separates_the_wrong_report_from_the_wrong_page() -> None:
    ranked = [("A", 9), B1]  # right report A, wrong page
    assert doc_hit(ranked, {A3}, 1) == 1.0
    assert page_hit(ranked, {A3}, 2) == 0.0
    assert doc_hit([B1], {A3}, 1) == 0.0


def test_evaluate_pages_averages_over_questions_and_scores_missing_runs_zero() -> None:
    runs = {"q1": [A3, B1], "q2": [B1, ("A", 9)]}
    gold = {"q1": {A3}, "q2": {A3}, "q3": {B1}, "q4": set()}  # q3 is not run; q4 has no gold
    metrics = evaluate_pages(runs, gold, ks=(1, 2))
    assert metrics["page_hit@1"] == pytest.approx(1 / 3)  # only q1
    assert metrics["page_hit@2"] == pytest.approx(1 / 3)
    assert metrics["doc_hit@1"] == pytest.approx(1 / 3)
    assert metrics["doc_hit@2"] == pytest.approx(2 / 3)  # q1, and q2 through ("A", 9)
    assert metrics["page_recall@2"] == pytest.approx(1 / 3)


def test_evaluate_pages_needs_a_gold_page() -> None:
    with pytest.raises(ValueError, match="gold page"):
        evaluate_pages({}, {"q": set()})


def test_gold_pages_and_chunk_mapping() -> None:
    evidence = [
        {"doc_name": "A", "evidence_page_num": 3},
        {"doc_name": "A", "evidence_page_num": 3},
        {"doc_name": "B", "evidence_page_num": 1},
    ]
    assert gold_pages(evidence) == {A3, B1}  # 0-based convention: the number is the index
    assert chunk_to_pages([("c1", 0.9), ("c2", 0.5)], {"c1": A3, "c2": B1}) == [A3, B1]

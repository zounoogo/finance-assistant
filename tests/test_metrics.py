"""Hand-computed examples for the retrieval metrics."""

import math

import pytest

from fa.evaluation.metrics import (
    evaluate,
    mrr_at_k,
    ndcg_at_k,
    normalize_ranking,
    recall_at_k,
)

RANKED = ["a", "b", "c", "d"]
BINARY = {"b": 1, "d": 1}


def test_binary_relevance_by_hand() -> None:
    dcg = 1 / math.log2(3) + 1 / math.log2(5)  # relevant at ranks 2 and 4
    idcg = 1 + 1 / math.log2(3)  # both at ranks 1 and 2
    assert ndcg_at_k(RANKED, BINARY, 10) == pytest.approx(dcg / idcg)
    assert dcg / idcg == pytest.approx(0.650921, abs=1e-6)
    assert recall_at_k(RANKED, BINARY, 2) == 0.5
    assert recall_at_k(RANKED, BINARY, 10) == 1.0
    assert mrr_at_k(RANKED, BINARY, 10) == 0.5
    assert mrr_at_k(RANKED, BINARY, 1) == 0.0


def test_ndcg_cutoff_limits_the_ideal_ranking() -> None:
    # 3 relevant documents, k=1: the ideal DCG has one term, so a hit at rank 1 scores 1.
    assert ndcg_at_k(["a"], {"a": 1, "b": 1, "c": 1}, 1) == 1.0


def test_graded_relevance_uses_linear_gain() -> None:
    dcg = 1 + 2 / math.log2(3)
    idcg = 2 + 1 / math.log2(3)
    assert ndcg_at_k(["a", "b"], {"a": 1, "b": 2}, 10) == pytest.approx(dcg / idcg)


@pytest.mark.parametrize("metric", [ndcg_at_k, recall_at_k, mrr_at_k])
def test_no_relevant_document_found_or_judged(metric) -> None:
    assert metric(["x", "y"], BINARY, 10) == 0.0
    assert metric([], BINARY, 10) == 0.0
    assert metric(RANKED, {"a": 0}, 10) == 0.0


def test_ties_are_broken_by_doc_id_and_depth_is_cut() -> None:
    ranking = [("b", 1.0), ("a", 1.0), ("c", 2.0)]
    assert [d for d, _ in normalize_ranking(ranking)] == ["c", "a", "b"]
    assert [d for d, _ in normalize_ranking(ranking[::-1])] == ["c", "a", "b"]
    long = [(f"d{i:03d}", float(-i)) for i in range(150)]
    assert len(normalize_ranking(long)) == 100


def test_evaluate_averages_over_judged_queries() -> None:
    qrels = {"q1": {"a": 1}, "q2": {"z": 1}, "q3": {"a": 0}}  # q3 has no relevant doc: ignored
    run = {"q1": [("a", 1.0)]}  # q2 is missing from the run: scores 0
    assert evaluate(run, qrels) == {
        "ndcg@10": 0.5,
        "recall@10": 0.5,
        "recall@100": 0.5,
        "mrr@10": 0.5,
    }


def test_evaluate_rejects_empty_qrels() -> None:
    with pytest.raises(ValueError):
        evaluate({}, {"q1": {"a": 0}})

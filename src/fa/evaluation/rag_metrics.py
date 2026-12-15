"""Retrieval metrics of P2 for FinanceBench: did the right page (or report) come back?

The gold of a question is the set of its evidence pages, each a ``(doc_name, page)`` pair (page =
0-based PDF index, decision 0008). A ranking is the list of the chunks returned, best first, each
reduced to its ``(doc_name, page)``. Several chunks can come from one page: `k` counts chunks.

- ``PageHit@k``: at least one gold page is among the first k chunks.
- ``PageRecall@k``: share of the gold pages found among the first k chunks.
- ``DocHit@k``: at least one chunk of a gold report is among the first k (told apart from
  PageHit, it separates "wrong report" from "right report, wrong page").

Averaged over the questions that have a gold page. nDCG, Recall and MRR for Qonto and Sujet stay
in `fa.evaluation.metrics`.
"""

from collections.abc import Mapping, Sequence

PageRef = tuple[str, int]
KS = (1, 3, 5, 10, 20)


def page_hit(ranked: Sequence[PageRef], gold: set[PageRef], k: int) -> float:
    return float(bool(gold & set(ranked[:k])))


def page_recall(ranked: Sequence[PageRef], gold: set[PageRef], k: int) -> float:
    return len(gold & set(ranked[:k])) / len(gold) if gold else 0.0


def doc_hit(ranked: Sequence[PageRef], gold: set[PageRef], k: int) -> float:
    gold_docs = {doc for doc, _ in gold}
    return float(any(doc in gold_docs for doc, _ in ranked[:k]))


def evaluate_pages(
    runs: Mapping[str, Sequence[PageRef]],
    gold: Mapping[str, set[PageRef]],
    ks: Sequence[int] = KS,
) -> dict[str, float]:
    """Mean PageHit, PageRecall and DocHit at each k. A question missing from `runs` scores 0."""
    judged = {qid: pages for qid, pages in gold.items() if pages}
    if not judged:
        raise ValueError("no question has a gold page")
    totals: dict[str, float] = {}
    for qid, pages in judged.items():
        ranked = list(runs.get(qid, []))
        for k in ks:
            for name, metric in (
                ("page_hit", page_hit),
                ("page_recall", page_recall),
                ("doc_hit", doc_hit),
            ):
                key = f"{name}@{k}"
                totals[key] = totals.get(key, 0.0) + metric(ranked, pages, k)
    return {key: total / len(judged) for key, total in totals.items()}


def gold_pages(evidence: Sequence[Mapping[str, object]]) -> set[PageRef]:
    """Gold pages of a question from its evidence items (`doc_name`, `evidence_page_num`)."""
    from fa.rag.pages import evidence_page_index

    return {
        (str(item["doc_name"]), evidence_page_index(int(item["evidence_page_num"])))  # type: ignore[arg-type]
        for item in evidence
    }


def chunk_to_pages(
    ranking: Sequence[tuple[str, float]], page_of: Mapping[str, PageRef]
) -> list[PageRef]:
    """Replace each retrieved chunk id by its ``(doc_name, page)``."""
    return [page_of[chunk_id] for chunk_id, _ in ranking]

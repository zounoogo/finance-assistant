"""Retrieval metrics, written by hand without dependencies: nDCG@k, Recall@k, MRR@k.

Conventions
- A run is ``{qid: [(doc_id, score), ...]}``. `normalize_run` sorts each list by decreasing score,
  breaks ties by increasing ``doc_id`` (so equal scores always give the same order), and keeps the
  top 100.
- Qrels are ``{qid: {doc_id: grade}}``; a document is relevant when its grade is > 0.
- nDCG uses linear gains (``grade / log2(rank + 1)``), like trec_eval; with binary grades it is the
  usual nDCG.
- Metrics are averaged over the queries of the qrels that have at least one relevant document. A
  query missing from the run scores 0.
"""

import math
from collections.abc import Mapping, Sequence

Ranking = list[tuple[str, float]]
Run = dict[str, Ranking]
Qrels = dict[str, dict[str, int]]

RUN_DEPTH = 100


def normalize_ranking(ranking: Sequence[tuple[str, float]], depth: int = RUN_DEPTH) -> Ranking:
    ordered = sorted(((str(d), float(s)) for d, s in ranking), key=lambda item: (-item[1], item[0]))
    return ordered[:depth]


def normalize_run(run: Mapping[str, Sequence[tuple[str, float]]], depth: int = RUN_DEPTH) -> Run:
    return {qid: normalize_ranking(ranking, depth) for qid, ranking in run.items()}


def _relevant(judgements: Mapping[str, int]) -> dict[str, int]:
    return {doc: grade for doc, grade in judgements.items() if grade > 0}


def ndcg_at_k(ranked: Sequence[str], judgements: Mapping[str, int], k: int) -> float:
    relevant = _relevant(judgements)
    if not relevant:
        return 0.0
    dcg = sum(relevant.get(doc, 0) / math.log2(rank + 2) for rank, doc in enumerate(ranked[:k]))
    ideal = sorted(relevant.values(), reverse=True)[:k]
    idcg = sum(grade / math.log2(rank + 2) for rank, grade in enumerate(ideal))
    return dcg / idcg


def recall_at_k(ranked: Sequence[str], judgements: Mapping[str, int], k: int) -> float:
    relevant = _relevant(judgements)
    if not relevant:
        return 0.0
    return len(relevant.keys() & set(ranked[:k])) / len(relevant)


def mrr_at_k(ranked: Sequence[str], judgements: Mapping[str, int], k: int) -> float:
    relevant = _relevant(judgements)
    for rank, doc in enumerate(ranked[:k], start=1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0


METRICS = {
    "ndcg@10": (ndcg_at_k, 10),
    "recall@10": (recall_at_k, 10),
    "recall@100": (recall_at_k, 100),
    "mrr@10": (mrr_at_k, 10),
}


def evaluate(run: Mapping[str, Sequence[tuple[str, float]]], qrels: Qrels) -> dict[str, float]:
    """Mean of every metric in `METRICS` over the judged queries."""
    judged = {qid: j for qid, j in qrels.items() if _relevant(j)}
    if not judged:
        raise ValueError("qrels contain no relevant document")
    normalized = normalize_run(run)
    totals = dict.fromkeys(METRICS, 0.0)
    for qid, judgements in judged.items():
        ranked = [doc for doc, _ in normalized.get(qid, [])]
        for name, (metric, k) in METRICS.items():
            totals[name] += metric(ranked, judgements, k)
    return {name: total / len(judged) for name, total in totals.items()}

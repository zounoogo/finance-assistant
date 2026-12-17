"""Run a P2 retrieval evaluation and write `eval/results/p2__*.json`.

A search function takes a query and an optional row mask (True = allowed) and returns a ranking
``[(chunk_id, score), ...]``, best first. The result files carry ``"suite": "p2"`` so that the v0.1
table and gate, which read other files of the same folder, ignore them.
"""

import json
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel

from fa.evaluation.metrics import Qrels, evaluate
from fa.evaluation.rag_metrics import PageRef, chunk_to_pages, evaluate_pages, gold_pages
from fa.evaluation.runner import _GENERATED, _git, peak_rss_mib

Search = Callable[[str, np.ndarray | None], Sequence[tuple[str, float]]]
RUN_DEPTH = 100


class Timing(BaseModel):
    p50_ms: float
    p95_ms: float
    queries: int


class P2Result(BaseModel):
    suite: str = "p2"
    run_name: str
    profile: str
    corpus: str
    variant: str | None
    mode: str
    scope: str  # "full" (whole corpus), "doc" (given document) or "-" (not applicable)
    split: str  # "dev" or "val"
    reranker: dict[str, Any] | None
    metrics: dict[str, float]
    latency: Timing
    peak_rss_mib: float
    n_queries: int
    limit: int | None
    git_sha: str
    git_dirty: bool
    timestamp: str


def _timed(search: Search, query: str, mask: np.ndarray | None, times: list[float]):
    start = time.perf_counter()
    ranking = search(query, mask)
    times.append((time.perf_counter() - start) * 1000)
    return ranking


def _timing(times: list[float]) -> Timing:
    p50, p95 = np.percentile(times, [50, 95])
    return Timing(p50_ms=float(p50), p95_ms=float(p95), queries=len(times))


def run_page_eval(
    search: Search,
    questions: Sequence[Mapping[str, Any]],
    page_of: Mapping[str, PageRef],
    mask_for: Callable[[Mapping[str, Any]], np.ndarray | None],
) -> tuple[dict[str, float], Timing]:
    """FinanceBench: page metrics of `search` over questions that carry `evidence` (a list)."""
    runs: dict[str, list[PageRef]] = {}
    gold: dict[str, set[PageRef]] = {}
    times: list[float] = []
    for question in questions:
        qid = question["financebench_id"]
        ranking = _timed(search, question["question"], mask_for(question), times)
        runs[qid] = chunk_to_pages(ranking, page_of)
        gold[qid] = gold_pages(question["evidence"])
    return evaluate_pages(runs, gold), _timing(times)


def run_ranking_eval(
    search: Search, queries: Mapping[str, str], qrels: Qrels
) -> tuple[dict[str, float], Timing]:
    """Qonto and Sujet: nDCG@10, Recall@10, Recall@100, MRR@10 (same code as v0.1)."""
    times: list[float] = []
    run = {qid: _timed(search, text, None, times) for qid, text in queries.items()}
    return evaluate(run, qrels), _timing(times)


def build_result(
    *,
    run_name: str,
    profile: str,
    corpus: str,
    variant: str | None,
    mode: str,
    scope: str,
    split: str,
    reranker: dict[str, Any] | None,
    metrics: dict[str, float],
    latency: Timing,
    n_queries: int,
    limit: int | None,
) -> P2Result:
    return P2Result(
        run_name=run_name,
        profile=profile,
        corpus=corpus,
        variant=variant,
        mode=mode,
        scope=scope,
        split=split,
        reranker=reranker,
        metrics=metrics,
        latency=latency,
        peak_rss_mib=peak_rss_mib(),
        n_queries=n_queries,
        limit=limit,
        git_sha=_git("rev-parse", "HEAD") or "unknown",
        git_dirty=bool(_git("status", "--porcelain", "--", ".", *_GENERATED)),
        timestamp=datetime.now(UTC).isoformat(timespec="seconds"),
    )


def result_path(result: P2Result, results_dir: Path = Path("eval/results")) -> Path:
    parts = [
        "p2",
        result.corpus,
        result.variant or "-",
        result.run_name if result.profile == "local" else f"{result.profile}-{result.run_name}",
        result.scope,
        result.split,
    ]
    name = "__".join(parts)
    if result.limit is not None:
        name += f"__limit{result.limit}"
    return results_dir / f"{name}.json"


def write_result(result: P2Result, results_dir: Path = Path("eval/results")) -> Path:
    path = result_path(result, results_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result.model_dump(), indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def log_to_mlflow(result: P2Result) -> str:
    """Log one P2 result to MLflow, experiment `p2-rag`."""
    from fa.evaluation.tracking import log_run

    record = result.model_dump()
    metrics = {
        **result.metrics,
        "latency_p50_ms": result.latency.p50_ms,
        "latency_p95_ms": result.latency.p95_ms,
        "peak_rss_mib": result.peak_rss_mib,
    }
    skip = {"metrics", "latency", "peak_rss_mib", "run_name"}
    params = {key: value for key, value in record.items() if key not in skip}
    name = "__".join(
        [result.profile, result.corpus, result.variant or "-", result.run_name, result.scope]
    )
    return log_run(name, params=params, metrics=metrics, results=record, experiment="p2-rag").run_id

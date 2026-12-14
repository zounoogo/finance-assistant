"""Evaluate a retriever on one corpus and split, and write `eval/results/*.json`.

A retriever is anything with ``search(query, k) -> [(doc_id, score), ...]``, already built over the
corpus.

Latency is measured on up to 200 queries (seeded sample), one at a time, with the depth an API
request asks for (`LATENCY_K`), after one unmeasured warm-up query. Metrics come from a separate
pass at depth 100. RAM is the peak resident set size of the whole evaluation process, libraries and
models included.

pyarrow, psutil and mlflow are imported inside functions: the served image has none of them.
"""

import json
import random
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from pydantic import BaseModel

from fa.artifacts import load_lock
from fa.evaluation.metrics import RUN_DEPTH, Qrels, Run, evaluate, normalize_ranking

Split = Literal["test", "val"]
Mode = Literal["bm25", "dense", "hybrid", "fake"]

SEED = 42
LATENCY_QUERIES = 200
LATENCY_K = 10
_GENERATED = (":(exclude)eval/results", ":(exclude)README.md")  # not code changes


class Retriever(Protocol):
    def search(self, query: str, k: int) -> Sequence[tuple[str, float]]: ...


class RunConfig(BaseModel):
    run_name: str
    profile: str
    corpus: str
    split: Split = "test"
    mode: Mode
    model: str | None = None


class Latency(BaseModel):
    p50_ms: float
    p95_ms: float
    queries: int
    k: int


class EvalResult(RunConfig):
    metrics: dict[str, float]
    latency: Latency
    peak_rss_mib: float
    n_queries: int
    limit: int | None
    artifacts_version: str | None
    git_sha: str
    git_dirty: bool
    timestamp: str


def load_split(data_dir: Path, corpus: str, split: Split) -> tuple[dict[str, str], Qrels]:
    """Read ``queries_<split>`` and ``qrels_<split>`` of a prepared corpus."""
    import pyarrow.parquet as pq

    folder = data_dir / "processed" / corpus
    queries = {
        row["qid"]: row["text"]
        for row in pq.read_table(folder / f"queries_{split}.parquet").to_pylist()
    }
    qrels: Qrels = {}
    for row in pq.read_table(folder / f"qrels_{split}.parquet").to_pylist():
        qrels.setdefault(row["qid"], {})[row["doc_id"]] = row["score"]
    return queries, qrels


def run_queries(retriever: Retriever, queries: dict[str, str], k: int = RUN_DEPTH) -> Run:
    return {qid: normalize_ranking(retriever.search(text, k), k) for qid, text in queries.items()}


def measure_latency(retriever: Retriever, queries: dict[str, str]) -> Latency:
    qids = sorted(queries)
    if len(qids) > LATENCY_QUERIES:
        qids = random.Random(SEED).sample(qids, LATENCY_QUERIES)
    retriever.search(queries[qids[0]], LATENCY_K)  # warm-up: lazy loading is not query latency
    times_ms = []
    for qid in qids:
        start = time.perf_counter()
        retriever.search(queries[qid], LATENCY_K)
        times_ms.append((time.perf_counter() - start) * 1000)
    p50, p95 = np.percentile(times_ms, [50, 95])
    return Latency(p50_ms=float(p50), p95_ms=float(p95), queries=len(times_ms), k=LATENCY_K)


def peak_rss_mib() -> float:
    """Peak resident memory of this process: `peak_wset` on Windows, `ru_maxrss` elsewhere."""
    import psutil

    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None)
    if peak is None:
        import resource

        unit = 1 if sys.platform == "darwin" else 1024  # bytes on macOS, KiB on Linux
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
    return peak / 2**20


def _git(*args: str) -> str:
    done = subprocess.run(
        ["git", *args], capture_output=True, text=True, encoding="utf-8", check=False
    )
    return done.stdout.strip() if done.returncode == 0 else ""


def evaluate_retriever(
    retriever: Retriever,
    config: RunConfig,
    queries: dict[str, str],
    qrels: Qrels,
    *,
    limit: int | None = None,
    artifacts_lock: Path = Path("artifacts.lock.json"),
) -> EvalResult:
    if limit is not None:
        queries = {qid: queries[qid] for qid in sorted(queries)[:limit]}
        qrels = {qid: judged for qid, judged in qrels.items() if qid in queries}
    if not queries:
        raise ValueError("no queries to evaluate")
    run = run_queries(retriever, queries)
    metrics = evaluate(run, qrels)
    latency = measure_latency(retriever, queries)
    return EvalResult(
        **config.model_dump(),
        metrics=metrics,
        latency=latency,
        peak_rss_mib=peak_rss_mib(),
        n_queries=len(queries),
        limit=limit,
        artifacts_version=load_lock(artifacts_lock).version if artifacts_lock.is_file() else None,
        git_sha=_git("rev-parse", "HEAD") or "unknown",
        git_dirty=bool(_git("status", "--porcelain", "--", ".", *_GENERATED)),
        timestamp=datetime.now(UTC).isoformat(timespec="seconds"),
    )


def result_path(result: RunConfig, results_dir: Path, limit: int | None = None) -> Path:
    """``<profile>__<corpus>__<run>.json``; validation and sample runs get a suffix."""
    name = f"{result.profile}__{result.corpus}__{result.run_name}"
    if result.split != "test":
        name += f"__{result.split}"
    if limit is not None:
        name += f"__limit{limit}"
    return results_dir / f"{name}.json"


def write_result(result: EvalResult, results_dir: Path = Path("eval/results")) -> Path:
    path = result_path(result, results_dir, result.limit)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result.model_dump(), indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def log_to_mlflow(result: EvalResult, **kwargs: Any) -> str:
    """Log one result to MLflow (experiment `p1-search`); returns the run id."""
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
    run_name = f"{result.profile}__{result.corpus}__{result.run_name}"
    return log_run(run_name, params=params, metrics=metrics, results=record, **kwargs).run_id

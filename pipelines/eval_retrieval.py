"""Retrieval evaluation of P2 on dev: FinanceBench (page hits), Qonto and Sujet (nDCG, Recall, MRR).

    uv run poe eval-retrieval -- --corpus financebench --split dev [--variant plain] [--limit 20]

Only development data is read here: FinanceBench and Qonto `dev`, Sujet `val`. The test split is
refused: it is evaluated once per final configuration in step 2.9. Dense passage vectors are cached
(`data/cache/dense`, resumable), so a long encoding can be interrupted.

Results: eval/results/p2__<corpus>__<variant>__<run>__<scope>__<split>.json, and MLflow `p2-rag`.
"""

import argparse
import json
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from fa.evaluation.p2_runner import (
    P2Result,
    build_result,
    log_to_mlflow,
    run_page_eval,
    run_ranking_eval,
    write_result,
)
from fa.evaluation.runner import load_split
from fa.retrieval.bm25 import BM25Index, BM25Tokenizer
from fa.retrieval.dense import DenseRetriever, build_index
from fa.retrieval.encoder import Encoder
from fa.retrieval.encoder_onnx import OnnxEncoder
from fa.retrieval.encoder_st import STEncoder
from fa.retrieval.filters import doc_mask
from fa.retrieval.hybrid import HybridRetriever
from fa.retrieval.rerank import RerankedSearch, STReranker
from fa.settings import Settings
from pipelines.evaluate import load_experiments, passage_embeddings

log = logging.getLogger("eval_retrieval")

CORPORA = ("financebench", "qonto", "sujet")
MODES = ("bm25", "dense", "hybrid")
SPLIT = {"financebench": "dev", "qonto": "dev", "sujet": "val"}  # development data only
LIMIT_EXTRA_CHUNKS = 200  # chain check: gold pages plus this many other chunks
RERANKER_DIR = Path("configs/rerankers")
DEFAULT_TOP_N_IN = (10, 20, 50)
TOP_K_OUT = 5


class Corpus:
    """Chunks of one corpus: ids, texts and, for FinanceBench, the document and page of each."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.doc_ids = [r["doc_id"] for r in rows]
        self.texts = [r["text"] for r in rows]
        self.row_doc_names = [r.get("doc_name") for r in rows]
        self.page_of = {r["doc_id"]: (r["doc_name"], r["page"]) for r in rows if "page" in r}


def load_corpus_rows(data_dir: Path, corpus: str, variant: str | None) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq  # group `ml` only: imported on demand, the CI does not install it

    folder = data_dir / "processed" / corpus / (variant or "")
    return pq.read_table(folder / "corpus.parquet").to_pylist()


def load_questions(data_dir: Path, split: str) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq  # group `ml` only: imported on demand, the CI does not install it

    path = data_dir / "processed" / "financebench" / "questions.parquet"
    questions = [q for q in pq.read_table(path).to_pylist() if q["split"] == split]
    for question in questions:
        question["evidence"] = json.loads(question["evidence"])
    return sorted(questions, key=lambda q: q["financebench_id"])


def limit_rows(rows: list[dict], questions: list[dict]) -> list[dict]:
    """Chain check only: the chunks of the gold pages plus a few others."""
    gold = {(e["doc_name"], e["evidence_page_num"]) for q in questions for e in q["evidence"]}
    keep = [r for r in rows if (r["doc_name"], r["page"]) in gold]
    others = [r for r in rows if (r["doc_name"], r["page"]) not in gold]
    return keep + others[:LIMIT_EXTRA_CHUNKS]


def bm25_index(corpus: Corpus, language: str) -> BM25Index:
    stemming = load_experiments(["bm25"])[0]["stemming"][language]  # chosen on P1 validation
    return BM25Index.build(corpus.doc_ids, corpus.texts, BM25Tokenizer(language, stemming))


def dense_retriever(
    settings: Settings, corpus: Corpus, label: str, encoder: Encoder, revision: str | None
) -> DenseRetriever:
    """Passages are always encoded by the float32 source model, as when the artifacts are built."""
    onnx = isinstance(encoder, OnnxEncoder)
    model = encoder.source_model if onnx else settings.encoder.model
    passage_encoder = None if onnx else encoder
    embeddings = passage_embeddings(settings, label, corpus.texts, model, revision, passage_encoder)
    return DenseRetriever(encoder, build_index(embeddings, settings.index_type), corpus.doc_ids)


class Searchers:
    """The three retrieval modes over one corpus, with the optional row mask."""

    def __init__(self, bm25: BM25Index | None, dense: DenseRetriever | None) -> None:
        self.bm25, self.dense = bm25, dense
        self.hybrid = HybridRetriever(bm25, dense) if bm25 and dense else None

    def get(self, mode: str):
        retriever = {"bm25": self.bm25, "dense": self.dense, "hybrid": self.hybrid}[mode]
        return lambda query, mask: retriever.search(query, 100, mask)


def load_encoder(settings: Settings) -> tuple[Encoder, str | None]:
    """The query encoder of the profile: int8 ONNX in `demo`, sentence-transformers in `local`."""
    if settings.encoder.type == "onnx":
        folder = settings.artifacts_dir / settings.encoder.model
        encoder = OnnxEncoder(folder, settings.encoder.max_length)
        return encoder, encoder.revision
    revision = load_experiments(["dense"])[0].get("revision")
    return STEncoder(settings.encoder.model, settings.encoder.max_length, revision), revision


def build_searchers(
    settings: Settings,
    corpus: Corpus,
    language: str,
    label: str,
    modes: list[str],
    encoder: tuple[Encoder, str | None] | None = None,
) -> Searchers:
    need_dense = bool({"dense", "hybrid"} & set(modes))
    need_bm25 = bool({"bm25", "hybrid"} & set(modes))
    dense = None
    if need_dense:
        dense = dense_retriever(settings, corpus, label, *(encoder or load_encoder(settings)))
    return Searchers(bm25_index(corpus, language) if need_bm25 else None, dense)


def make_mask_for(corpus: Corpus, scope: str):
    """ "doc" scope: a question may only return chunks of its own report; "full": no filter."""
    if scope == "full":
        return lambda question: None
    return lambda question: doc_mask(corpus.row_doc_names, include={question["doc_name"]})


@dataclass
class Rerank:
    """A cross-encoder from `configs/rerankers/`, loaded once, with the candidate depths to try."""

    config: dict[str, Any]
    model: STReranker
    top_ns: list[int]
    first_stage: str = "hybrid"


def load_rerank(name: str, top_ns: list[int], first_stage: str = "hybrid") -> Rerank:
    config = yaml.safe_load((RERANKER_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    model = STReranker(config["model"], config["max_length"], config["revision"])
    return Rerank(config, model, top_ns, first_stage)


@dataclass
class Plan:
    """One run to evaluate: a search function and, for reranked runs, how to describe it."""

    run_name: str
    mode: str
    search: Callable[[str, np.ndarray | None], Any]
    describe: Callable[[], dict[str, Any] | None]


def _percentiles(values: list[float]) -> tuple[float, float]:
    p50, p95 = np.percentile(values, [50, 95])
    return float(p50), float(p95)


def make_plans(searchers: Searchers, modes: list[str], corpus: Corpus, rerank: Rerank | None):
    """Plain runs for each mode, or, with a reranker, one run per candidate depth."""
    if rerank is None:
        return [Plan(mode, mode, searchers.get(mode), lambda: None) for mode in modes]
    texts = dict(zip(corpus.doc_ids, corpus.texts, strict=True))
    plans = []
    seen = [rerank.model.pairs, rerank.model.truncated]  # counters at the end of the last run
    for top_n_in in rerank.top_ns:
        search = RerankedSearch(searchers.get(rerank.first_stage), texts, rerank.model, top_n_in)

        def describe(search=search, top_n_in=top_n_in) -> dict[str, Any]:
            """Figures of the run that just ended (a plan runs once per scope)."""
            p50, p95 = _percentiles(search.rerank_ms)
            pairs, truncated = rerank.model.pairs - seen[0], rerank.model.truncated - seen[1]
            seen[:] = rerank.model.pairs, rerank.model.truncated
            search.rerank_ms.clear()
            return {
                "name": rerank.config["name"],
                "model": rerank.config["model"],
                "revision": rerank.config["revision"],
                "top_n_in": top_n_in,
                "top_k_out": TOP_K_OUT,
                "rerank_p50_ms": p50,
                "rerank_p95_ms": p95,
                "pairs": pairs,
                "truncated_pairs": truncated,
            }

        run_name = f"{rerank.first_stage}+{rerank.config['name']}-n{top_n_in}"
        plans.append(Plan(run_name, rerank.first_stage, search, describe))
    return plans


def finish(result: P2Result, limit: int | None) -> None:
    path = write_result(result)
    if limit is None:
        log_to_mlflow(result)
    shown = {k: round(v, 4) for k, v in result.metrics.items() if k.endswith(("@1", "@5", "@10"))}
    log.info("%s %s", path.name, shown)


def eval_financebench(
    settings: Settings,
    variants: list[str],
    modes: list[str],
    scopes: list[str],
    limit: int | None,
    rerank: Rerank | None = None,
) -> None:
    split = SPLIT["financebench"]
    questions = load_questions(settings.data_dir, split)
    if limit is not None:
        questions = questions[:limit]
    for variant in variants:
        rows = load_corpus_rows(settings.data_dir, "financebench", variant)
        if limit is not None:
            rows = limit_rows(rows, questions)
        corpus = Corpus(rows)
        suffix = "" if limit is None else f"-limit{limit}"
        label = f"financebench-{variant}{suffix}"
        log.info("financebench %s: %d chunks, %d dev questions", variant, len(rows), len(questions))
        searchers = build_searchers(settings, corpus, "en", label, modes)
        for plan in make_plans(searchers, modes, corpus, rerank):
            for scope in scopes:
                mask_for = make_mask_for(corpus, scope)
                metrics, latency = run_page_eval(plan.search, questions, corpus.page_of, mask_for)
                finish(
                    build_result(
                        run_name=plan.run_name,
                        profile=settings.profile,
                        corpus="financebench",
                        variant=variant,
                        mode=plan.mode,
                        scope=scope,
                        split=split,
                        reranker=plan.describe(),
                        metrics=metrics,
                        latency=latency,
                        n_queries=len(questions),
                        limit=limit,
                    ),
                    limit,
                )


def eval_ranking_corpus(
    settings: Settings,
    name: str,
    language: str,
    modes: list[str],
    limit: int | None,
    rerank: Rerank | None = None,
) -> None:
    split = SPLIT[name]
    rows = load_corpus_rows(settings.data_dir, name, None)
    queries, qrels = load_split(settings.data_dir, name, split)  # type: ignore[arg-type]
    if limit is not None:  # chain check: first documents, first queries
        rows = rows[:limit]
        queries = {q: queries[q] for q in sorted(queries)[:limit]}
        qrels = {q: j for q, j in qrels.items() if q in queries}
    corpus = Corpus(rows)
    label = name if limit is None else f"{name}-limit{limit}"
    log.info("%s: %d passages, %d %s queries", name, len(rows), len(queries), split)
    searchers = build_searchers(settings, corpus, language, label, modes)
    for plan in make_plans(searchers, modes, corpus, rerank):
        metrics, latency = run_ranking_eval(plan.search, queries, qrels)
        finish(
            build_result(
                run_name=plan.run_name,
                profile=settings.profile,
                corpus=name,
                variant=None,
                mode=plan.mode,
                scope="-",
                split=split,
                reranker=plan.describe(),
                metrics=metrics,
                latency=latency,
                n_queries=len(queries),
                limit=limit,
            ),
            limit,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profile", default="local", choices=["local", "demo"])
    parser.add_argument("--corpus", action="append", choices=CORPORA)
    parser.add_argument("--split", default="dev", choices=["dev"], help="the test split is refused")
    parser.add_argument("--variant", default="both", choices=["plain", "table", "both"])
    parser.add_argument("--mode", action="append", choices=MODES)
    parser.add_argument("--scope", default="both", choices=["full", "doc", "both"])
    parser.add_argument("--limit", type=int, help="chain check on a small sample")
    parser.add_argument(
        "--reranker",
        choices=sorted(p.stem for p in RERANKER_DIR.glob("*.yaml")),
        help="rerank the ranking of --first-stage",
    )
    parser.add_argument("--first-stage", default="hybrid", choices=["dense", "hybrid"])
    parser.add_argument(
        "--top-n-in", type=int, action="append", help="candidates reranked (default 10, 20, 50)"
    )
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--"]:  # poe forwards the separator
        argv = argv[1:]
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    for name in ("eval_retrieval", "fa.retrieval.embeddings"):
        logging.getLogger(name).setLevel(logging.INFO)

    settings = Settings(profile=args.profile)
    modes = [args.first_stage] if args.reranker else args.mode or list(MODES)
    rerank = None
    if args.reranker:
        top_ns = sorted(args.top_n_in or DEFAULT_TOP_N_IN)
        assert all(n >= TOP_K_OUT for n in top_ns), f"top_n_in must be >= {TOP_K_OUT}"
        rerank = load_rerank(args.reranker, top_ns, args.first_stage)
    variants = ["plain", "table"] if args.variant == "both" else [args.variant]
    scopes = ["full", "doc"] if args.scope == "both" else [args.scope]
    for corpus in args.corpus or list(CORPORA):
        if rerank and corpus not in rerank.config["corpora"]:
            log.info("%s is not evaluated on %s (language)", rerank.config["name"], corpus)
            continue
        if corpus == "financebench":
            eval_financebench(settings, variants, modes, scopes, args.limit, rerank)
        else:
            language = settings.corpora[corpus].language
            eval_ranking_corpus(settings, corpus, language, modes, args.limit, rerank)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Build the retriever of an experiment, evaluate it and log the result.

    uv run poe eval -- --profile local --experiment bm25 [--corpus sujet] [--split val]

An experiment is a file of configs/experiments/. Validation (`--split val`) is where settings are
chosen; the test split is only used to report.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import yaml

from fa.evaluation.runner import (
    RunConfig,
    evaluate_retriever,
    load_split,
    log_to_mlflow,
    write_result,
)
from fa.retrieval.bm25 import BM25Index, BM25Tokenizer
from fa.settings import Settings

log = logging.getLogger("evaluate")


def load_corpus(data_dir: Path, corpus: str) -> tuple[list[str], list[str]]:
    table = pq.read_table(data_dir / "processed" / corpus / "corpus.parquet")
    return table.column("doc_id").to_pylist(), table.column("text").to_pylist()


def build_retriever(experiment: dict, settings: Settings, corpus: str):
    """Returns (retriever, model name)."""
    if experiment["mode"] != "bm25":
        raise ValueError(f"unsupported mode {experiment['mode']!r}")
    language = settings.corpora[corpus].language
    stemming = experiment["stemming"]
    if isinstance(stemming, dict):
        stemming = stemming[language]
    tokenizer = BM25Tokenizer(language, stemming)
    doc_ids, texts = load_corpus(settings.data_dir, corpus)
    start = time.perf_counter()
    BM25Index.build(doc_ids, texts, tokenizer).save(settings.data_dir / "cache/bm25" / corpus)
    log.info("indexed %s in %.1f s", corpus, time.perf_counter() - start)
    index = BM25Index.load(settings.data_dir / "cache/bm25" / corpus)
    return index, f"bm25s ({'stemmed' if stemming else 'no stemming'})"


def load_experiments(names: list[str] | None) -> list[dict]:
    folder = Path("configs/experiments")
    paths = [folder / f"{n}.yaml" for n in names] if names else sorted(folder.glob("*.yaml"))
    loaded = [yaml.safe_load(p.read_text(encoding="utf-8")) for p in paths]
    return [e for e in loaded if names or e.get("report")]


def run_one(
    experiment: dict, settings: Settings, corpus: str, split: str, limit: int | None
) -> None:
    retriever, model = build_retriever(experiment, settings, corpus)
    queries, qrels = load_split(settings.data_dir, corpus, split)
    config = RunConfig(
        run_name=experiment["run_name"],
        profile=settings.profile,
        corpus=corpus,
        split=split,
        mode=experiment["mode"],
        model=model,
    )
    result = evaluate_retriever(retriever, config, queries, qrels, limit=limit)
    out = write_result(result)
    log_to_mlflow(result)
    log.info("%s %s", out.name, {k: round(v, 4) for k, v in result.metrics.items()})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profile", default="local", choices=["local", "demo"])
    parser.add_argument("--experiment", action="append", help="default: those with report: true")
    parser.add_argument("--corpus", choices=["fiqa", "sujet"], action="append")
    parser.add_argument("--split", default="test", choices=["test", "val"])
    parser.add_argument("--limit", type=int)
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--"]:  # poe forwards the separator
        argv = argv[1:]
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    log.setLevel(logging.INFO)

    settings = Settings(profile=args.profile)
    for experiment in load_experiments(args.experiment):
        for corpus in args.corpus or ["fiqa", "sujet"]:
            run_one(experiment, settings, corpus, args.split, args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Build the retriever of an experiment, evaluate it and log the result.

    uv run poe eval -- --profile local --experiment bm25 [--corpus sujet] [--split val]

An experiment is a file of configs/experiments/. Validation (`--split val`) is where settings are
chosen; the test split is only used to report.
"""

import argparse
import hashlib
import logging
import sys
from pathlib import Path

import yaml

from fa.evaluation.runner import (
    RunConfig,
    evaluate_retriever,
    load_split,
    log_to_mlflow,
    write_result,
)
from fa.retrieval.bm25 import BM25Index, BM25Tokenizer
from fa.retrieval.dense import DenseRetriever, build_index
from fa.retrieval.embeddings import encode_corpus
from fa.retrieval.encoder_onnx import OnnxEncoder
from fa.retrieval.encoder_st import STEncoder
from fa.retrieval.hybrid import HybridRetriever
from fa.settings import Settings

log = logging.getLogger("evaluate")


def load_corpus(data_dir: Path, corpus: str) -> tuple[list[str], list[str]]:
    import pyarrow.parquet as pq  # group `ml` only: imported on demand, the CI does not install it

    table = pq.read_table(data_dir / "processed" / corpus / "corpus.parquet")
    return table.column("doc_id").to_pylist(), table.column("text").to_pylist()


def build_bm25(experiment: dict, settings: Settings, corpus: str, limit: int | None):
    language = settings.corpora[corpus].language
    stemming = experiment["stemming"]
    if isinstance(stemming, dict):
        stemming = stemming[language]
    doc_ids, texts = load_corpus(settings.data_dir, corpus)
    folder = settings.data_dir / "cache/bm25" / corpus
    BM25Index.build(doc_ids, texts, BM25Tokenizer(language, stemming)).save(folder)
    return BM25Index.load(folder), f"bm25s ({'stemmed' if stemming else 'no stemming'})"


def model_id(model: str, revision: str | None) -> str:
    """Identity of the weights, so that cached embeddings are not reused after they change."""
    weights = Path(model) / "model.safetensors"
    if weights.is_file():
        with weights.open("rb") as handle:
            revision = hashlib.file_digest(handle, "sha256").hexdigest()
    return f"{model}@{revision}"


def passage_embeddings(
    settings: Settings,
    corpus: str,
    texts: list[str],
    model: str,
    revision: str | None,
    encoder: STEncoder | None = None,
    suffix: str = "",
):
    """float32 passage vectors of `model`, cached on disk (both profiles index the same ones)."""
    cache = settings.data_dir / "cache/dense" / model.replace("/", "__") / f"{corpus}{suffix}"

    def encode(batch: list[str]):
        nonlocal encoder
        encoder = encoder or STEncoder(model, settings.encoder.max_length, revision)
        return encoder.encode_passages(batch)

    return encode_corpus(texts, encode, cache, model_id(model, revision))


def build_dense(experiment: dict, settings: Settings, corpus: str, limit: int | None):
    """Profile demo: int8 ONNX query encoder and SQ8 index, whatever the experiment's model."""
    if settings.encoder.type == "onnx":
        folder = settings.artifacts_dir / settings.encoder.model
        query_encoder = OnnxEncoder(folder, settings.encoder.max_length)
        model, revision = query_encoder.source_model, query_encoder.revision
        passage_encoder, name = None, f"{model} (onnx int8)"
    else:
        model = experiment.get("model", settings.encoder.model)
        revision = experiment.get("revision")
        query_encoder = STEncoder(model, settings.encoder.max_length, revision)
        passage_encoder, name = query_encoder, model
    doc_ids, texts = load_corpus(settings.data_dir, corpus)
    suffix = ""
    if limit is not None:  # chain check only: a sample of the corpus too
        doc_ids, texts, suffix = doc_ids[:limit], texts[:limit], f"-limit{limit}"
    embeddings = passage_embeddings(
        settings, corpus, texts, model, revision, passage_encoder, suffix
    )
    index = build_index(embeddings, settings.index_type)
    return DenseRetriever(query_encoder, index, doc_ids), name


def build_hybrid(experiment: dict, settings: Settings, corpus: str, limit: int | None):
    """RRF of the two, with the fixed k = 60 and 100 candidates of the spec (never tuned)."""
    dense, model = build_dense(experiment, settings, corpus, limit)
    sparse, _ = build_bm25(experiment, settings, corpus, limit)
    return HybridRetriever(sparse, dense), model


BUILDERS = {"bm25": build_bm25, "dense": build_dense, "hybrid": build_hybrid}


def load_experiments(names: list[str] | None) -> list[dict]:
    folder = Path("configs/experiments")
    paths = [folder / f"{n}.yaml" for n in names] if names else sorted(folder.glob("*.yaml"))
    loaded = [yaml.safe_load(p.read_text(encoding="utf-8")) for p in paths]
    return [e for e in loaded if names or e.get("report")]


def in_profile(experiment: dict, profile: str) -> bool:
    return profile in experiment.get("profiles", [profile])


def run_one(
    experiment: dict, settings: Settings, corpus: str, split: str, limit: int | None
) -> None:
    retriever, model = BUILDERS[experiment["mode"]](experiment, settings, corpus, limit)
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
    if limit is None:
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
    logging.getLogger("fa.retrieval.embeddings").setLevel(logging.INFO)

    settings = Settings(profile=args.profile)
    for experiment in load_experiments(args.experiment):
        if not in_profile(experiment, args.profile):
            continue
        for corpus in args.corpus or ["fiqa", "sujet"]:
            if corpus not in experiment.get("corpora", [corpus]):
                continue
            run_one(experiment, settings, corpus, args.split, args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())

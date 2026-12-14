"""Build the served artifacts: per corpus the BM25 index, the SQ8 index and the passage store.

uv run poe artifacts

The encoder must already be in artifacts/serve/encoder (pipelines/export_onnx.py). The passage
vectors are the float32 ones of the source model, cached by `poe eval`.
"""

import logging
import shutil
import sys

from fa.retrieval.bm25 import BM25Index, BM25Tokenizer
from fa.retrieval.dense import build_index, save_index
from fa.retrieval.encoder_onnx import OnnxEncoder
from fa.retrieval.loading import BM25_DIR, DENSE_FILE, STORE_FILE
from fa.retrieval.store import write_passages
from fa.settings import Settings
from pipelines.evaluate import load_corpus, load_experiments, passage_embeddings

log = logging.getLogger("build_artifacts")


def build_corpus(settings: Settings, corpus: str, source_model: str, revision: str | None) -> None:
    stemming = load_experiments(["bm25"])[0]["stemming"]
    language = settings.corpora[corpus].language
    doc_ids, texts = load_corpus(settings.data_dir, corpus)
    folder = settings.artifacts_dir / corpus
    shutil.rmtree(folder, ignore_errors=True)
    tokenizer = BM25Tokenizer(language, stemming[language])
    BM25Index.build(doc_ids, texts, tokenizer).save(folder / BM25_DIR)
    embeddings = passage_embeddings(settings, corpus, texts, source_model, revision)
    save_index(build_index(embeddings, settings.index_type), folder / DENSE_FILE)
    write_passages(folder / STORE_FILE, doc_ids, texts)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = Settings(profile="demo")
    encoder = OnnxEncoder(settings.artifacts_dir / settings.encoder.model)
    for corpus in settings.corpora:
        build_corpus(settings, corpus, encoder.source_model, encoder.revision)
    total = 0
    for path in sorted(p for p in settings.artifacts_dir.rglob("*") if p.is_file()):
        if "_release" in path.parts:
            continue
        total += path.stat().st_size
        log.info("%10.1f MiB  %s", path.stat().st_size / 2**20, path.as_posix())
    log.info("%10.1f MiB  total", total / 2**20)
    return 0


if __name__ == "__main__":
    sys.exit(main())

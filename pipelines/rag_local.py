"""The RAG pipeline of the local profile, built from `data/processed/`.

Same indexes as `eval_retrieval.py`, so the passage vectors already computed are reused. The demo
profile gets its pipeline from the published artifacts instead (step 2.11).
"""

from collections.abc import Sequence

import yaml

from fa.llm import LLMClient, client_from_settings
from fa.rag.pipeline import CorpusRag, RagPipeline
from fa.retrieval.rerank import Reranker, STReranker
from fa.retrieval.service import CorpusResources, SearchService
from fa.retrieval.store import PassageStore, write_passages
from fa.settings import Settings
from pipelines.eval_retrieval import (
    RERANKER_DIR,
    Corpus,
    build_searchers,
    load_corpus_rows,
    load_encoder,
)

RAG_CORPORA = ("financebench", "qonto", "sujet")


def corpus_resources(settings: Settings, name: str, encoder: tuple) -> CorpusResources:
    config = settings.corpora[name]
    rows = load_corpus_rows(settings.data_dir, name, config.chunking)
    corpus = Corpus(rows)
    label = f"{name}-{config.chunking}" if config.chunking else name
    searchers = build_searchers(
        settings, corpus, config.language, label, ["bm25", "dense"], encoder
    )
    store = settings.data_dir / "cache" / "rag" / f"{label}.sqlite"
    metadata = {
        column: [row[column] for row in rows]
        for column in ("doc_name", "page", "url")
        if rows and column in rows[0]
    }
    write_passages(store, corpus.doc_ids, corpus.texts, metadata)
    return CorpusResources(searchers.bm25, searchers.dense, PassageStore(store))


def load_reranker(settings: Settings) -> Reranker | None:
    """The reranker of the profile, pinned to the revision listed in `configs/rerankers/`."""
    if settings.reranker.type != "st":
        return None
    for path in sorted(RERANKER_DIR.glob("*.yaml")):
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        if config["model"] == settings.reranker.model:
            return STReranker(config["model"], config["max_length"], config["revision"])
    raise ValueError(f"no pinned revision for the reranker {settings.reranker.model!r}")


def build_pipeline(
    settings: Settings, corpora: Sequence[str] = RAG_CORPORA, llm: LLMClient | None = None
) -> RagPipeline:
    encoder = load_encoder(settings)
    reranker = None
    if any(settings.corpora[name].rerank for name in corpora):
        reranker = load_reranker(settings)
    search = SearchService(
        {name: corpus_resources(settings, name, encoder) for name in corpora},
        settings.rrf_k,
        settings.top_k_candidates,
    )
    configs = {
        name: CorpusRag(
            language=settings.corpora[name].language,
            mode=settings.corpora[name].mode,
            reranker=reranker if settings.corpora[name].rerank else None,
            top_n_in=settings.reranker.top_n_in,
        )
        for name in corpora
    }
    return RagPipeline(
        search,
        llm or client_from_settings(settings),
        configs,
        settings.generation.k_context,
        settings.generation.max_context_chars,
    )

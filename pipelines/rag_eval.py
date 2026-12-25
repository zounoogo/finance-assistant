"""Questions and configs of the generation evaluation (step 2.9), and how to answer them.

A config is one `configs/experiments/p2_<name>.yaml`; a case is one dev question, answerable or not.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict

from fa.llm import LLMClient
from fa.rag.pipeline import CorpusRag, RagPipeline
from fa.rag.schemas import Passage, RagResult
from fa.retrieval.service import CorpusResources, SearchService
from fa.settings import CorpusConfig, Settings
from pipelines.eval_retrieval import load_encoder
from pipelines.rag_local import RAG_CORPORA, corpus_resources, load_reranker

CONFIG_DIR = Path("configs/experiments")
UNANSWERABLE = Path("eval/datasets/unanswerable.yaml")
CONFIG_NAMES = ("closed_book", "dense", "hybrid", "hybrid_rerank", "best", "oracle")
NO_ANSWER = "(aucune réponse possible avec les documents : seul un refus est attendu)"


class CorpusChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["bm25", "dense", "hybrid"]
    chunking: Literal["plain", "table"] | None = None


class RagConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    retrieval: Literal["none", "search", "oracle"]
    corpora: dict[str, CorpusChoice] = {}
    rerank: bool = False
    profile: Literal["local", "demo"] = "local"  # retrieval side only
    k_context: int | None = None
    max_context_chars: int | None = None


@dataclass(frozen=True)
class Case:
    case_id: str
    corpus: str
    kind: str  # answerable, removed_document, off_topic or absent_company
    question: str
    reference: str
    removed_doc: str | None = None
    evidence: tuple[tuple[str, int], ...] = ()  # FinanceBench: (doc_name, 0-based page)
    gold_ids: tuple[str, ...] = ()  # Qonto: passages that answer the question


def read_parquet(path: Path) -> Any:
    """Read a Parquet file. pandas is in group `ml`: imported on demand (the CI lacks it)."""
    import pandas as pd

    return pd.read_parquet(path)


def load_config(name: str) -> RagConfig:
    text = (CONFIG_DIR / f"p2_{name}.yaml").read_text(encoding="utf-8")
    return RagConfig(**yaml.safe_load(text))


def _financebench_cases(data_dir: Path, split: str) -> list[Case]:
    rows = read_parquet(data_dir / "processed/financebench/questions.parquet")
    cases = []
    for row in rows[rows["split"] == split].to_dict("records"):
        evidence = json.loads(row["evidence"])
        pages = tuple(dict.fromkeys((e["doc_name"], int(e["evidence_page_num"])) for e in evidence))
        cases.append(
            Case(
                row["financebench_id"],
                "financebench",
                "answerable",
                row["question"],
                row["answer"],
                evidence=pages,
            )
        )
    return cases


def _qonto_cases(data_dir: Path, split: str) -> list[Case]:
    folder = data_dir / "processed/qonto"
    texts = read_parquet(folder / "corpus.parquet").set_index("doc_id")["text"].to_dict()
    qrels = read_parquet(folder / f"qrels_{split}.parquet")
    gold = qrels[qrels["score"] > 0].groupby("qid")["doc_id"].agg(tuple).to_dict()
    return [
        Case(
            q["qid"],
            "qonto",
            "answerable",
            q["text"],
            "\n".join(texts[doc_id] for doc_id in gold[q["qid"]]),
            gold_ids=gold[q["qid"]],
        )
        for q in read_parquet(folder / f"queries_{split}.parquet").to_dict("records")
    ]


def _unanswerable_cases(split: str) -> list[Case]:
    """The removed-document questions come from FinanceBench dev: they are not used on test."""
    questions = yaml.safe_load(UNANSWERABLE.read_text(encoding="utf-8"))["questions"]
    if split == "test":
        questions = [q for q in questions if q["kind"] != "removed_document"]
    return [
        Case(
            q["id"],
            q["corpus"],
            q["kind"],
            q["question"],
            NO_ANSWER,
            removed_doc=q.get("removed_doc"),
        )
        for q in questions
    ]


def load_cases(data_dir: Path, split: str = "dev") -> list[Case]:
    """The questions of a split: FinanceBench, Qonto and the unanswerable set."""
    financebench = _financebench_cases(data_dir, split)
    return financebench + _qonto_cases(data_dir, split) + _unanswerable_cases(split)


def sujet_cases(data_dir: Path, split: str = "dev", n: int = 30, seed: int = 42) -> list[Case]:
    """A seeded sample of Sujet-FR questions: no reference answer, so they are not judged.
    Its validation split plays the part of dev."""
    name = "val" if split == "dev" else split
    queries = read_parquet(data_dir / f"processed/sujet/queries_{name}.parquet")
    queries = queries.sort_values("qid").sample(min(n, len(queries)), random_state=seed)
    return [
        Case(q["qid"], "sujet", "answerable", q["text"], "") for q in queries.to_dict("records")
    ]


class OraclePassages:
    """The passages a perfect retriever would return."""

    def __init__(self, data_dir: Path) -> None:
        folder = data_dir / "processed/financebench"
        pages = read_parquet(folder / "pages.parquet", columns=["doc_name", "page_index", "text"])
        self.pages = pages.set_index(["doc_name", "page_index"])["text"].to_dict()
        documents = read_parquet(folder / "documents.parquet")
        self.documents = documents.set_index("doc_name")[["company", "doc_link"]].to_dict("index")
        qonto = read_parquet(data_dir / "processed/qonto/corpus.parquet")
        self.qonto = qonto.set_index("doc_id")[["text", "url"]].to_dict("index")

    def __call__(self, case: Case) -> list[Passage]:
        if case.corpus == "qonto":
            return [
                Passage(doc_id=i, text=self.qonto[i]["text"], score=1.0, url=self.qonto[i]["url"])
                for i in case.gold_ids
            ]
        return [
            Passage(
                doc_id=f"{doc}:{page}",
                text=self.pages[doc, page],
                score=1.0,
                doc=doc,
                company=self.documents[doc]["company"],
                page=page + 1,
                url=self.documents[doc]["doc_link"],
            )
            for doc, page in case.evidence
        ]


class Runner:
    """Answers cases with any config; encoder, reranker and indexes are loaded once."""

    def __init__(self, settings: Settings, llm: LLMClient) -> None:
        self.settings = settings
        self.llm = llm
        self._encoder: tuple | None = None
        self._resources: dict[tuple[str, str | None], CorpusResources] = {}
        self._reranker: Any = None
        self._oracle: OraclePassages | None = None

    def _corpus(self, name: str, chunking: str | None) -> CorpusResources:
        if (name, chunking) not in self._resources:
            self._encoder = self._encoder or load_encoder(self.settings)
            base = self.settings.corpora[name]
            corpora = {
                **self.settings.corpora,
                name: CorpusConfig(language=base.language, chunking=chunking),
            }
            settings = self.settings.model_copy(update={"corpora": corpora})
            self._resources[name, chunking] = corpus_resources(settings, name, self._encoder)
        return self._resources[name, chunking]

    def _pipeline(self, config: RagConfig, corpus: str) -> RagPipeline:
        language = self.settings.corpora[corpus].language
        resources, rag = {}, CorpusRag(language)
        if config.retrieval == "search":
            choice = config.corpora[corpus]
            resources = {corpus: self._corpus(corpus, choice.chunking)}
            if config.rerank:
                self._reranker = self._reranker or load_reranker(self.settings)
            reranker = self._reranker if config.rerank else None
            rag = CorpusRag(language, choice.mode, reranker, self.settings.reranker.top_n_in)
        search = SearchService(resources, self.settings.rrf_k, self.settings.top_k_candidates)
        return RagPipeline(
            search,
            self.llm,
            {corpus: rag},
            config.k_context or self.settings.generation.k_context,
            config.max_context_chars or self.settings.generation.max_context_chars,
        )

    def run(self, config: RagConfig, case: Case) -> RagResult:
        assert case.corpus in RAG_CORPORA, f"unknown corpus {case.corpus!r}"
        pipeline = self._pipeline(config, case.corpus)
        if config.retrieval == "none":
            return pipeline.closed_book(case.question, case.corpus)
        if config.retrieval == "oracle":
            if case.kind != "answerable":
                raise ValueError(f"no evidence for the unanswerable case {case.case_id}")
            self._oracle = self._oracle or OraclePassages(self.settings.data_dir)
            return pipeline.answer(case.question, case.corpus, passages=self._oracle(case))
        excluded = [case.removed_doc] if case.removed_doc else None
        return pipeline.answer(case.question, case.corpus, exclude_docs=excluded)

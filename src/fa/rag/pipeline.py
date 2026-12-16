"""The RAG pipeline: retrieve (and rerank), build the context, generate, check.

`retrieve` and `generate` are separate so that the API can still return the passages when the
language model fails (degraded mode): LLM errors are not caught here.
"""

import re
import time
from collections.abc import Collection, Mapping
from dataclasses import dataclass

from fa.llm import LLMClient
from fa.rag.grounding import ungrounded_numbers
from fa.rag.prompts import CLOSED_BOOK_PROMPTS, SYSTEM_PROMPTS, build_context, build_prompt
from fa.rag.schemas import Citation, LLMAnswer, Passage, RagResult
from fa.retrieval.rerank import Reranker, rerank
from fa.retrieval.service import Hit, Mode, SearchService

GENERATION_PARAMS = {"temperature": 0, "seed": 42}
EXCERPT_CHARS = 300
# The context header of PDF chunks; its page is the 0-based index of the dataset.
_HEADER = re.compile(r"^\[(?P<company>[^|\]]+) \| [^|\]]+ \| p\.\d+\]\s*")


@dataclass(frozen=True)
class CorpusRag:
    language: str
    mode: Mode = "hybrid"
    reranker: Reranker | None = None
    top_n_in: int = 50


def to_passage(hit: Hit) -> Passage:
    """A search hit without its context header, with the 1-based page used in citations."""
    header = _HEADER.match(hit.text)
    return Passage(
        doc_id=hit.doc_id,
        text=hit.text[header.end() :] if header else hit.text,
        score=hit.score,
        doc=hit.doc_name,
        company=header["company"] if header else None,
        page=None if hit.page is None else hit.page + 1,
        url=hit.url,
    )


def _excerpt(text: str) -> str:
    return text if len(text) <= EXCERPT_CHARS else text[:EXCERPT_CHARS].rstrip() + "…"


def _citations(numbers: list[int], passages: list[Passage]) -> tuple[list[Citation], list[int]]:
    """Citations for the numbers in 1..n, once each; the others are rejected."""
    valid, invalid = [], []
    for n in dict.fromkeys(numbers):
        if 1 <= n <= len(passages):
            p = passages[n - 1]
            valid.append(Citation(n=n, doc=p.doc, page=p.page, url=p.url, excerpt=_excerpt(p.text)))
        else:
            invalid.append(n)
    return valid, invalid


class RagPipeline:
    def __init__(
        self,
        search: SearchService,
        llm: LLMClient,
        corpora: Mapping[str, CorpusRag],
        k_context: int = 5,
        max_context_chars: int = 12000,
    ) -> None:
        self.search = search
        self.llm = llm
        self.corpora = dict(corpora)
        self.k_context = k_context
        self.max_context_chars = max_context_chars

    def retrieve(
        self,
        question: str,
        corpus: str,
        k: int | None = None,
        include_docs: Collection[str] | None = None,
        exclude_docs: Collection[str] | None = None,
    ) -> tuple[list[Passage], dict[str, float]]:
        config = self.corpora[corpus]
        k = k or self.k_context
        depth = max(config.top_n_in, k) if config.reranker else k
        found = self.search.search(question, corpus, config.mode, depth, include_docs, exclude_docs)
        hits = found.hits
        latency = {"search": found.latency_ms["total"]}
        if config.reranker:
            start = time.perf_counter()
            by_id = {h.doc_id: h for h in hits}
            ranking = rerank(
                question,
                [(h.doc_id, h.score) for h in hits],
                {h.doc_id: h.text for h in hits},
                config.reranker,
                depth,
            )
            hits = [by_id[doc_id] for doc_id, _ in ranking]
            latency["rerank"] = (time.perf_counter() - start) * 1000
        return [to_passage(h) for h in hits[:k]], latency

    def generate(
        self, question: str, corpus: str, passages: list[Passage], wait: bool | None = None
    ) -> RagResult:
        """Ask the model to answer from `passages`, then check its citations and numbers."""
        language = self.corpora[corpus].language
        start = time.perf_counter()
        context, used = build_context(passages, self.max_context_chars)
        latency = {"context": (time.perf_counter() - start) * 1000}
        prompt = build_prompt(question, context)
        return self._ask(prompt, SYSTEM_PROMPTS[language], language, used, latency, wait)

    def closed_book(self, question: str, corpus: str, wait: bool | None = None) -> RagResult:
        """Baseline without any passage; an explicit call, never the result of an empty search."""
        language = self.corpora[corpus].language
        system = CLOSED_BOOK_PROMPTS[language]
        result = self._ask(f"Question: {question}", system, language, [], {}, wait)
        result.latency_ms["total"] = sum(result.latency_ms.values())
        return result

    def _ask(
        self,
        prompt: str,
        system: str,
        language: str,
        used: list[Passage],
        latency: dict[str, float],
        wait: bool | None,
    ) -> RagResult:
        reply = self.llm.generate_structured(
            prompt, LLMAnswer, system=system, params=GENERATION_PARAMS, wait=wait
        )
        done = reply.completion
        latency["generation"] = done.latency_ms
        common = {
            "passages": used,
            "latency_ms": latency,
            "input_tokens": done.input_tokens,
            "output_tokens": done.output_tokens,
            "llm_calls": done.calls,
            "cached": done.cached,
        }
        if reply.value is None:
            return RagResult(answer="", refused=False, parse_error=True, **common)
        if reply.value.refused:
            return RagResult(answer=reply.value.answer, refused=True, **common)
        citations, invalid = _citations(reply.value.citations, used)
        cited = [used[c.n - 1] for c in citations]
        missing = ungrounded_numbers(reply.value.answer, cited, language)
        return RagResult(
            answer=reply.value.answer,
            refused=False,
            citations=citations,
            invalid_citations=invalid,
            grounded=not missing,
            ungrounded_numbers=missing,
            **common,
        )

    def answer(
        self,
        question: str,
        corpus: str,
        k: int | None = None,
        include_docs: Collection[str] | None = None,
        exclude_docs: Collection[str] | None = None,
        passages: list[Passage] | None = None,
        wait: bool | None = None,
    ) -> RagResult:
        """`include_docs` / `exclude_docs` filter the search; `passages` replaces it (oracle)."""
        latency: dict[str, float] = {}
        if passages is None:
            passages, latency = self.retrieve(question, corpus, k, include_docs, exclude_docs)
        result = self.generate(question, corpus, passages, wait)
        result.latency_ms = {**latency, **result.latency_ms}
        result.latency_ms["total"] = sum(result.latency_ms.values())
        return result

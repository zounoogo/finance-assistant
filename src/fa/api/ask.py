"""`/v1/ask`: retrieve, generate with citations, and fall back to the passages alone.

No LLM cause ever gives a 500: a missing key, an exhausted budget, the global limiter, a timeout or
an API error all return `degraded: true` with the passages.
"""

import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass

from fa.llm import LLMClient, LLMError, client_from_settings
from fa.llm_limits import BudgetExceeded, RateLimited
from fa.rag.pipeline import CorpusRag, RagPipeline
from fa.rag.schemas import Passage, RagResult
from fa.retrieval.service import SearchService
from fa.settings import Settings

logger = logging.getLogger("fa.api")

RAG_CORPORA = ("financebench", "qonto", "sujet")
CACHE_SIZE = 256
PASSAGE_CHARS = 1500


@dataclass(frozen=True)
class Outcome:
    """A result with its passages; `degraded_reason` is set when no answer could be generated."""

    result: RagResult | None
    passages: list[Passage]
    latency_ms: dict[str, float]
    degraded_reason: str | None = None


class LRUCache:
    def __init__(self, size: int = CACHE_SIZE) -> None:
        self.size = size
        self._items: OrderedDict[tuple, Outcome] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: tuple) -> Outcome | None:
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
            return self._items.get(key)

    def put(self, key: tuple, value: Outcome) -> None:
        with self._lock:
            self._items[key] = value
            self._items.move_to_end(key)
            while len(self._items) > self.size:
                self._items.popitem(last=False)


def make_llm(settings: Settings) -> LLMClient | None:
    """None when the key or the model name is missing: the API then only returns passages."""
    try:
        return client_from_settings(settings, wait=False)
    except (LLMError, ImportError) as exc:
        logger.warning("no language model, /v1/ask is degraded: %s", exc)
        return None


def degraded_reason(exc: Exception) -> str:
    if isinstance(exc, BudgetExceeded):
        return "budget_exhausted"
    if isinstance(exc, RateLimited):
        return "rate_limited"
    return "llm_error"


class AskService:
    def __init__(self, settings: Settings, llm: LLMClient | None) -> None:
        self.settings = settings
        self.llm = llm
        self.cache = LRUCache()

    def _pipeline(self, search: SearchService) -> RagPipeline:
        corpora = {
            name: CorpusRag(config.language, config.mode)
            for name, config in self.settings.corpora.items()
            if name in search.corpora
        }
        generation = self.settings.generation
        return RagPipeline(
            search, self.llm, corpora, generation.k_context, generation.max_context_chars
        )

    def ask(
        self, search: SearchService, question: str, corpus: str, k: int, generate: bool
    ) -> Outcome:
        key = (corpus, " ".join(question.lower().split()), k)
        if generate and (cached := self.cache.get(key)) is not None:
            return cached
        pipeline = self._pipeline(search)
        passages, latency = pipeline.retrieve(question, corpus, k)
        if not generate:
            return Outcome(None, passages, latency)
        if self.llm is None:
            return Outcome(None, passages, latency, "llm_not_configured")
        try:
            result = pipeline.generate(question, corpus, passages, wait=False)
        except Exception as exc:  # whatever the model side raises, the passages are still useful
            logger.warning("generation failed: %s: %s", type(exc).__name__, exc)
            return Outcome(None, passages, latency, degraded_reason(exc))
        latency = {**latency, **result.latency_ms}
        if result.parse_error:
            return Outcome(None, passages, latency, "unreadable_answer")
        outcome = Outcome(result, passages, latency)
        self.cache.put(key, outcome)
        return outcome

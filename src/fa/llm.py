"""LLM client: ollama (local HTTP), gemini (google-genai SDK) and fake (tests).

Every LLM call of the project goes through `LLMClient`: SQLite cache, then the per-minute limiter
and the daily budget (`fa.llm_limits`), then the backend, with exponential backoff and jitter on
transient failures. `generate` returns text; `generate_structured` asks for JSON matching a
Pydantic schema, retries an invalid answer once and reports `parse_error` otherwise.

`wait=True` (evaluation) sleeps for a free rate-limit slot and retries failures. `wait=False`
(API) never sleeps: it raises at once so that the caller can answer in degraded mode.

``params`` are passed to the backend as is (Ollama ``options``, Gemini ``GenerateContentConfig``
fields), so their names are backend-specific. The google-genai SDK is imported lazily: it costs
memory and only the gemini backend needs it. API keys never appear in logs or error messages.
"""

import logging
import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol

import httpx
from pydantic import BaseModel, ValidationError

from fa.cache import LLMCache, cache_key
from fa.llm_limits import (
    BudgetExceeded,
    DailyBudget,
    LLMError,
    RateLimited,
    RateLimiter,
    limiter_for,
)
from fa.settings import LLMConfig, Settings, get_settings

__all__ = [
    "BudgetExceeded",
    "Completion",
    "FakeBackend",
    "GeminiBackend",
    "LLMClient",
    "LLMError",
    "OllamaBackend",
    "RateLimited",
    "Reply",
    "Role",
    "ServerRateLimited",
    "Structured",
    "TransientLLMError",
    "build_backend",
    "client_from_settings",
    "generate",
    "list_models",
]

logger = logging.getLogger(__name__)

Schema = type[BaseModel]
JITTER = 0.5  # the backoff delay is stretched by a random 0-50 %
MIN_429_DELAY_S = 20.0  # without advice from the service: three retries then cover a minute
_RETRY_DELAY = re.compile(r"retryDelay\W+(\d+(?:\.\d+)?)s")
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


class TransientLLMError(LLMError):
    """Retryable failure: timeout, connection error, HTTP 429 or 5xx."""


class ServerRateLimited(TransientLLMError):
    """HTTP 429 on a per-minute quota; `retry_after` is the delay the service asked for."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


def _is_transient_status(code: int) -> bool:
    return code == 429 or code >= 500


@dataclass(frozen=True)
class Reply:
    """What a backend returns for one call; token counts when the service gives them."""

    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: float  # of the backend call(s), also for a cached answer (as first measured)
    calls: int  # backend calls behind this answer
    cached: bool = False


@dataclass(frozen=True)
class Structured[Model: BaseModel]:
    value: Model | None
    completion: Completion

    @property
    def parse_error(self) -> bool:
        return self.value is None


class Backend(Protocol):
    name: str
    model: str

    def complete(
        self, prompt: str, system: str | None, params: dict[str, Any], schema: Schema | None = None
    ) -> Reply: ...


class FakeBackend:
    """Deterministic backend for tests.

    It echoes the prompt, or returns the `replies` one by one (the last one repeats).
    ``fail_times`` simulates transient failures.
    """

    name = "fake"

    def __init__(
        self, model: str = "fake-model", fail_times: int = 0, replies: list[str] | None = None
    ) -> None:
        self.model = model
        self.fail_times = fail_times
        self.replies = replies
        self.calls = 0
        self.prompts: list[tuple[str, str | None]] = []

    def complete(
        self, prompt: str, system: str | None, params: dict[str, Any], schema: Schema | None = None
    ) -> Reply:
        self.calls += 1
        self.prompts.append((prompt, system))
        if self.calls <= self.fail_times:
            raise TransientLLMError(f"simulated failure {self.calls}/{self.fail_times}")
        if self.replies is not None:
            text = self.replies[min(self.calls - self.fail_times, len(self.replies)) - 1]
        else:
            text = f"[{system}] echo: {prompt}" if system else f"echo: {prompt}"
        return Reply(text, len(prompt.split()), len(text.split()))


class OllamaBackend:
    name = "ollama"

    def __init__(
        self, model: str, url: str, timeout_s: float, client: httpx.Client | None = None
    ) -> None:
        self.model = model
        self.url = url.rstrip("/")
        self.client = client or httpx.Client(timeout=timeout_s)

    def complete(
        self, prompt: str, system: str | None, params: dict[str, Any], schema: Schema | None = None
    ) -> Reply:
        body: dict[str, Any] = {"model": self.model, "prompt": prompt, "stream": False}
        if system is not None:
            body["system"] = system
        if params:
            body["options"] = params
        if schema is not None:
            body["format"] = "json"  # the schema itself is checked afterwards
        try:
            response = self.client.post(f"{self.url}/api/generate", json=body)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise TransientLLMError(f"ollama unreachable: {exc!r}") from exc
        if response.status_code != 200:
            error = f"ollama HTTP {response.status_code}: {response.text[:200]}"
            if _is_transient_status(response.status_code):
                raise TransientLLMError(error)
            raise LLMError(error)
        data = response.json()
        return Reply(data["response"], data.get("prompt_eval_count"), data.get("eval_count"))


class GeminiBackend:
    name = "gemini"

    def __init__(self, model: str, api_key: str, timeout_s: float) -> None:
        from google import genai  # lazy: it costs memory, only loaded with this backend
        from google.genai import errors, types

        self.model = model
        self._api_key = api_key
        self._types = types
        self._errors = errors
        self._network_errors = _network_errors()
        self._client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000))
        )

    def _redact(self, text: str) -> str:
        return text.replace(self._api_key, "***")

    def count_tokens(self, text: str) -> int:
        """Size of `text` for this model; does not use the generation quota."""
        return self._client.models.count_tokens(model=self.model, contents=text).total_tokens

    def _api_error(self, exc: Any) -> LLMError:
        error = self._redact(f"gemini HTTP {exc.code}: {exc.message}")
        if not _is_transient_status(exc.code):
            return LLMError(error)
        if exc.code != 429:
            return TransientLLMError(error)
        details = str(getattr(exc, "details", ""))
        if "PerDay" in details:  # the quotaId of the daily quota: retrying is pointless
            return BudgetExceeded(f"daily quota of {self.model} reached ({error})")
        advice = _RETRY_DELAY.search(details)
        return ServerRateLimited(error, float(advice[1]) if advice else None)

    def complete(
        self, prompt: str, system: str | None, params: dict[str, Any], schema: Schema | None = None
    ) -> Reply:
        if schema is not None:
            params = {**params, "response_mime_type": "application/json", "response_schema": schema}
        config = self._types.GenerateContentConfig(system_instruction=system, **params)
        try:
            response = self._client.models.generate_content(
                model=self.model, contents=prompt, config=config
            )
        except self._errors.APIError as exc:
            # `from None`: the SDK error may carry request details.
            raise self._api_error(exc) from None
        except self._network_errors as exc:
            raise TransientLLMError(self._redact(f"gemini unreachable: {exc!r}")) from None
        if response.text is None:
            raise LLMError("gemini returned no text (blocked or empty response)")
        usage = getattr(response, "usage_metadata", None)
        return Reply(
            response.text,
            getattr(usage, "prompt_token_count", None),
            getattr(usage, "candidates_token_count", None),
        )


def _network_errors() -> tuple[type[Exception], ...]:
    """Timeout and transport errors of `httpx` and of the `httpx2` package used by google-genai.

    `httpx2.ReadTimeout` is not a subclass of `httpx.TimeoutException`: catching only the
    first let a network timeout escape the retry loop and stop long evaluations.
    """
    errors: tuple[type[Exception], ...] = (httpx.TimeoutException, httpx.TransportError)
    try:
        import httpx2
    except ImportError:  # the SDK is not installed, so it cannot raise its errors
        return errors
    return (*errors, httpx2.TimeoutException, httpx2.TransportError)


def _parse[Model: BaseModel](text: str, schema: type[Model]) -> Model | None:
    try:
        return schema.model_validate_json(_FENCE.sub("", text.strip()))
    except ValidationError:
        return None


def _estimate_tokens(prompt: str, system: str | None) -> int:
    """A high guess (3 characters per token), replaced by the reported count after the call."""
    return (len(prompt) + len(system or "")) // 3 + 1


def _meta(completion: Completion) -> dict[str, Any]:
    return {
        "input_tokens": completion.input_tokens,
        "output_tokens": completion.output_tokens,
        "latency_ms": completion.latency_ms,
        "calls": completion.calls,
    }


def _from_cache(text: str, meta: dict[str, Any]) -> Completion:
    return Completion(
        text,
        meta.get("input_tokens"),
        meta.get("output_tokens"),
        meta.get("latency_ms", 0.0),
        meta.get("calls", 1),
        cached=True,
    )


def _add(first: int | None, second: int | None) -> int | None:
    return None if first is None or second is None else first + second


def _merge(first: Completion, second: Completion) -> Completion:
    """The second answer, with what both calls consumed."""
    return replace(
        second,
        input_tokens=_add(first.input_tokens, second.input_tokens),
        output_tokens=_add(first.output_tokens, second.output_tokens),
        latency_ms=first.latency_ms + second.latency_ms,
        calls=first.calls + second.calls,
    )


class LLMClient:
    def __init__(
        self,
        backend: Backend,
        cache: LLMCache | None = None,
        max_retries: int = 3,
        backoff_base_s: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
        rand: Callable[[], float] = random.random,
        limiter: RateLimiter | None = None,
        budget: DailyBudget | None = None,
        wait: bool = True,
    ) -> None:
        self.backend = backend
        self.cache = cache
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.limiter = limiter
        self.budget = budget
        self.wait = wait
        self._sleep = sleep
        self._rand = rand

    def generate(self, prompt: str, system: str | None = None, **params: Any) -> str:
        return self.complete(prompt, system, params).text

    def complete(
        self,
        prompt: str,
        system: str | None = None,
        params: dict[str, Any] | None = None,
        wait: bool | None = None,
    ) -> Completion:
        params = params or {}
        key = self._key(prompt, system, params)
        if self.cache is not None and (entry := self.cache.get_entry(key)) is not None:
            return _from_cache(*entry)
        completion = self._call(prompt, system, params, None, wait)
        self._store(key, completion)
        return completion

    def generate_structured[Model: BaseModel](
        self,
        prompt: str,
        schema: type[Model],
        system: str | None = None,
        params: dict[str, Any] | None = None,
        wait: bool | None = None,
    ) -> Structured[Model]:
        """JSON matching `schema`. An invalid answer is asked again once; the final invalid one
        is cached too, so that a restarted run does not pay for the same failure."""
        params = params or {}
        key = self._key(prompt, system, {**params, "response_schema": schema.model_json_schema()})
        if self.cache is not None and (entry := self.cache.get_entry(key)) is not None:
            cached = _from_cache(*entry)
            return Structured(_parse(cached.text, schema), cached)
        completion = self._call(prompt, system, params, schema, wait)
        value = _parse(completion.text, schema)
        if value is None:
            logger.warning("LLM answer does not match %s, asking once more", schema.__name__)
            completion = _merge(completion, self._call(prompt, system, params, schema, wait))
            value = _parse(completion.text, schema)
        self._store(key, completion)
        return Structured(value, completion)

    def _key(self, prompt: str, system: str | None, params: dict[str, Any]) -> str:
        return cache_key(self.backend.name, self.backend.model, system, prompt, params)

    def _store(self, key: str, completion: Completion) -> None:
        if self.cache is not None:
            self.cache.set(key, completion.text, _meta(completion))

    def _call(
        self,
        prompt: str,
        system: str | None,
        params: dict[str, Any],
        schema: Schema | None,
        wait: bool | None,
    ) -> Completion:
        wait = self.wait if wait is None else wait
        retries = self.max_retries if wait else 0
        tokens = _estimate_tokens(prompt, system)
        for attempt in range(retries + 1):
            slot = self._reserve(wait, tokens)
            start = time.perf_counter()
            try:
                reply = self.backend.complete(prompt, system, params, schema)
            except TransientLLMError as exc:
                if attempt == retries:
                    raise
                delay = self.backoff_base_s * 2**attempt
                if isinstance(exc, ServerRateLimited):
                    delay = max(delay, exc.retry_after or MIN_429_DELAY_S)
                delay *= 1 + JITTER * self._rand()
                logger.warning(
                    "LLM attempt %d failed (%s), retry in %.1fs", attempt + 1, exc, delay
                )
                self._sleep(delay)
                continue
            latency = (time.perf_counter() - start) * 1000
            if slot is not None and reply.input_tokens is not None:
                self.limiter.settle(slot, reply.input_tokens)
            return Completion(reply.text, reply.input_tokens, reply.output_tokens, latency, 1)
        raise AssertionError("unreachable")

    def _reserve(self, wait: bool, tokens: int) -> list[float] | None:
        """One slot of the daily budget and of the minute, for every attempt (retries included)."""
        if self.budget is not None:
            self.budget.ensure_available()  # do not wait a minute to then refuse
        slot = None if self.limiter is None else self.limiter.acquire(wait, tokens)
        if self.budget is not None:
            self.budget.consume()
        return slot


Role = Literal["llm", "judge", "judge_fallback"]


def build_backend(settings: Settings, role: Role = "llm") -> Backend:
    llm: LLMConfig = getattr(settings, role)
    if llm.backend == "fake":
        return FakeBackend(model=llm.model or "fake-model")
    if not llm.model:
        raise LLMError(f"{role.upper()}__MODEL must be set for the {llm.backend!r} backend")
    if llm.backend == "ollama":
        return OllamaBackend(llm.model, settings.ollama_url, llm.timeout_s)
    if settings.gemini_api_key is None:
        raise LLMError("GEMINI_API_KEY must be set for the 'gemini' backend")
    return GeminiBackend(llm.model, settings.gemini_api_key.get_secret_value(), llm.timeout_s)


def client_from_settings(settings: Settings, wait: bool = True, role: Role = "llm") -> LLMClient:
    config: LLMConfig = getattr(settings, role)
    if role != "llm" and config.model is not None and config.model == settings.llm.model:
        raise LLMError("the judge must be another model than the generator")
    backend = build_backend(settings, role)
    path = settings.llm_cache_path
    limiter = budget = None
    if backend.name != "fake":
        limiter = limiter_for(backend.name, backend.model, config.rpm, config.tpm)
        budget = DailyBudget(config.daily_budget, backend.model, path)
    return LLMClient(
        backend,
        cache=LLMCache(path) if path else None,
        max_retries=settings.llm_max_retries,
        limiter=limiter,
        budget=budget,
        wait=wait,
    )


def list_models(settings: Settings) -> list[str]:
    """The models that can generate text with the configured key (or on the Ollama server)."""
    if settings.llm.backend == "ollama":
        response = httpx.get(f"{settings.ollama_url.rstrip('/')}/api/tags", timeout=10)
        response.raise_for_status()
        return sorted(model["name"] for model in response.json()["models"])
    if settings.llm.backend != "gemini":
        raise LLMError(f"no model list for the {settings.llm.backend!r} backend")
    if settings.gemini_api_key is None:
        raise LLMError("GEMINI_API_KEY must be set for the 'gemini' backend")
    from google import genai

    client = genai.Client(api_key=settings.gemini_api_key.get_secret_value())
    return sorted(
        model.name
        for model in client.models.list()
        if model.name and "generateContent" in (model.supported_actions or [])
    )


_default_client: LLMClient | None = None


def generate(prompt: str, system: str | None = None, **params: Any) -> str:
    """Generate text with the client configured by the settings (created on first use)."""
    global _default_client
    if _default_client is None:
        _default_client = client_from_settings(get_settings())
    return _default_client.generate(prompt, system, **params)

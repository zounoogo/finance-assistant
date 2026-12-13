"""Minimal LLM client: ollama (local HTTP), gemini (google-genai SDK) and fake (tests).

``generate(prompt, system=None, **params)`` goes through an optional SQLite cache, then calls the
backend with a timeout and retries transient failures with exponential backoff.
``params`` are passed to the backend as is (Ollama ``options``, Gemini ``GenerateContentConfig``
fields), so their names are backend-specific. The google-genai SDK is imported lazily: it is not
a runtime dependency of the Docker image.
"""

import logging
import time
from collections.abc import Callable
from typing import Any, Protocol

import httpx

from fa.cache import LLMCache, cache_key
from fa.settings import Settings, get_settings

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Non-retryable LLM failure."""


class TransientLLMError(LLMError):
    """Retryable failure: timeout, connection error, HTTP 429 or 5xx."""


def _is_transient_status(code: int) -> bool:
    return code == 429 or code >= 500


class Backend(Protocol):
    name: str
    model: str

    def complete(self, prompt: str, system: str | None, params: dict[str, Any]) -> str: ...


class FakeBackend:
    """Deterministic backend for tests. ``fail_times`` simulates transient failures."""

    name = "fake"

    def __init__(self, model: str = "fake-model", fail_times: int = 0) -> None:
        self.model = model
        self.fail_times = fail_times
        self.calls = 0

    def complete(self, prompt: str, system: str | None, params: dict[str, Any]) -> str:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise TransientLLMError(f"simulated failure {self.calls}/{self.fail_times}")
        prefix = f"[{system}] " if system else ""
        return f"{prefix}echo: {prompt}"


class OllamaBackend:
    name = "ollama"

    def __init__(
        self, model: str, url: str, timeout_s: float, client: httpx.Client | None = None
    ) -> None:
        self.model = model
        self.url = url.rstrip("/")
        self.client = client or httpx.Client(timeout=timeout_s)

    def complete(self, prompt: str, system: str | None, params: dict[str, Any]) -> str:
        body: dict[str, Any] = {"model": self.model, "prompt": prompt, "stream": False}
        if system is not None:
            body["system"] = system
        if params:
            body["options"] = params
        try:
            response = self.client.post(f"{self.url}/api/generate", json=body)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise TransientLLMError(f"ollama unreachable: {exc!r}") from exc
        if response.status_code != 200:
            error = f"ollama HTTP {response.status_code}: {response.text[:200]}"
            if _is_transient_status(response.status_code):
                raise TransientLLMError(error)
            raise LLMError(error)
        return response.json()["response"]


class GeminiBackend:
    name = "gemini"

    def __init__(self, model: str, api_key: str, timeout_s: float) -> None:
        from google import genai  # lazy: not installed in the runtime image
        from google.genai import errors, types

        self.model = model
        self._types = types
        self._errors = errors
        self._client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000))
        )

    def complete(self, prompt: str, system: str | None, params: dict[str, Any]) -> str:
        config = self._types.GenerateContentConfig(system_instruction=system, **params)
        try:
            response = self._client.models.generate_content(
                model=self.model, contents=prompt, config=config
            )
        except self._errors.APIError as exc:
            error = f"gemini HTTP {exc.code}: {exc.message}"
            if _is_transient_status(exc.code):
                raise TransientLLMError(error) from exc
            raise LLMError(error) from exc
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise TransientLLMError(f"gemini unreachable: {exc!r}") from exc
        if response.text is None:
            raise LLMError("gemini returned no text (blocked or empty response)")
        return response.text


class LLMClient:
    def __init__(
        self,
        backend: Backend,
        cache: LLMCache | None = None,
        max_retries: int = 3,
        backoff_base_s: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.backend = backend
        self.cache = cache
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self._sleep = sleep

    def generate(self, prompt: str, system: str | None = None, **params: Any) -> str:
        key = cache_key(self.backend.name, self.backend.model, system, prompt, params)
        if self.cache is not None and (cached := self.cache.get(key)) is not None:
            return cached
        text = self._call_with_retries(prompt, system, params)
        if self.cache is not None:
            self.cache.set(key, text)
        return text

    def _call_with_retries(self, prompt: str, system: str | None, params: dict[str, Any]) -> str:
        for attempt in range(self.max_retries + 1):
            try:
                return self.backend.complete(prompt, system, params)
            except TransientLLMError as exc:
                if attempt == self.max_retries:
                    raise
                delay = self.backoff_base_s * 2**attempt
                logger.warning(
                    "LLM attempt %d failed (%s), retry in %.1fs", attempt + 1, exc, delay
                )
                self._sleep(delay)
        raise AssertionError("unreachable")


def build_backend(settings: Settings) -> Backend:
    if settings.llm_backend == "fake":
        return FakeBackend(model=settings.llm_model or "fake-model")
    if not settings.llm_model:
        raise LLMError(f"LLM_MODEL must be set for the {settings.llm_backend!r} backend")
    if settings.llm_backend == "ollama":
        return OllamaBackend(settings.llm_model, settings.ollama_url, settings.llm_timeout_s)
    if settings.gemini_api_key is None:
        raise LLMError("GEMINI_API_KEY must be set for the 'gemini' backend")
    return GeminiBackend(
        settings.llm_model, settings.gemini_api_key.get_secret_value(), settings.llm_timeout_s
    )


def client_from_settings(settings: Settings) -> LLMClient:
    cache = LLMCache(settings.llm_cache_path) if settings.llm_cache_path else None
    return LLMClient(build_backend(settings), cache=cache, max_retries=settings.llm_max_retries)


_default_client: LLMClient | None = None


def generate(prompt: str, system: str | None = None, **params: Any) -> str:
    """Generate text with the client configured by the settings (created on first use)."""
    global _default_client
    if _default_client is None:
        _default_client = client_from_settings(get_settings())
    return _default_client.generate(prompt, system, **params)

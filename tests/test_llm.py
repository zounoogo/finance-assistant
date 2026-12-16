"""LLM client tests. No network: Ollama goes through httpx.MockTransport, Gemini through a stub."""

import json
from pathlib import Path

import httpx
import pytest

from fa.cache import LLMCache
from fa.llm import (
    FakeBackend,
    GeminiBackend,
    LLMClient,
    LLMError,
    OllamaBackend,
    TransientLLMError,
    build_backend,
)
from fa.settings import Settings


class SleepRecorder:
    def __init__(self) -> None:
        self.delays: list[float] = []

    def __call__(self, delay: float) -> None:
        self.delays.append(delay)


# --- fake backend, cache and retries -------------------------------------------------------


def test_fake_backend_is_deterministic() -> None:
    client = LLMClient(FakeBackend())
    assert client.generate("hello") == "echo: hello"
    assert client.generate("hello", system="be brief") == "[be brief] echo: hello"


def test_cache_hit_skips_backend(tmp_path: Path) -> None:
    backend = FakeBackend()
    client = LLMClient(backend, cache=LLMCache(tmp_path / "c.sqlite"))
    first = client.generate("q", temperature=0)
    second = client.generate("q", temperature=0)
    assert first == second
    assert backend.calls == 1
    assert (client.cache.stats.hits, client.cache.stats.misses) == (1, 1)


def test_different_params_are_cache_misses(tmp_path: Path) -> None:
    backend = FakeBackend()
    client = LLMClient(backend, cache=LLMCache(tmp_path / "c.sqlite"))
    client.generate("q", temperature=0)
    client.generate("q", temperature=1)
    assert backend.calls == 2


def test_retries_with_exponential_backoff() -> None:
    sleep = SleepRecorder()
    backend = FakeBackend(fail_times=2)
    client = LLMClient(backend, max_retries=3, backoff_base_s=0.5, sleep=sleep, rand=lambda: 0.0)
    assert client.generate("q") == "echo: q"
    assert backend.calls == 3
    assert sleep.delays == [0.5, 1.0]


def test_gives_up_after_max_retries() -> None:
    sleep = SleepRecorder()
    backend = FakeBackend(fail_times=10)
    client = LLMClient(backend, max_retries=2, sleep=sleep, rand=lambda: 0.0)
    with pytest.raises(TransientLLMError):
        client.generate("q")
    assert backend.calls == 3
    assert sleep.delays == [1.0, 2.0]


def test_failures_are_not_cached(tmp_path: Path) -> None:
    cache = LLMCache(tmp_path / "c.sqlite")
    client = LLMClient(FakeBackend(fail_times=10), cache=cache, max_retries=0)
    with pytest.raises(TransientLLMError):
        client.generate("q")
    assert len(cache) == 0


# --- ollama over a mocked transport -----------------------------------------------------------


def _ollama(handler) -> OllamaBackend:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return OllamaBackend("llama-test", "http://ollama.invalid/", timeout_s=1, client=client)


def test_ollama_request_and_response() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"response": "Oui."})

    text = LLMClient(_ollama(handler)).generate("Ça va ?", system="FR", temperature=0)
    assert text == "Oui."
    assert seen["url"] == "http://ollama.invalid/api/generate"
    assert seen["body"] == {
        "model": "llama-test",
        "prompt": "Ça va ?",
        "stream": False,
        "system": "FR",
        "options": {"temperature": 0},
    }


def test_ollama_5xx_is_retried() -> None:
    statuses = iter([503, 200])

    def handler(request: httpx.Request) -> httpx.Response:
        status = next(statuses)
        return httpx.Response(status, json={"response": "ok"} if status == 200 else {})

    sleep = SleepRecorder()
    assert LLMClient(_ollama(handler), sleep=sleep).generate("q") == "ok"
    assert len(sleep.delays) == 1


def test_ollama_timeout_is_transient() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow", request=request)

    with pytest.raises(TransientLLMError):
        _ollama(handler).complete("q", None, {})


def test_ollama_4xx_is_not_retried() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(404, text="model not found")

    with pytest.raises(LLMError, match="404") as info:
        LLMClient(_ollama(handler), sleep=SleepRecorder()).generate("q")
    assert not isinstance(info.value, TransientLLMError)
    assert len(calls) == 1


# --- gemini error mapping, with a stubbed SDK client ------------------------------------------


@pytest.mark.parametrize(("code", "transient"), [(503, True), (429, True), (400, False)])
def test_gemini_error_mapping(code: int, transient: bool) -> None:
    errors = pytest.importorskip("google.genai.errors")
    backend = GeminiBackend("gemini-test", api_key="not-a-real-key", timeout_s=1)

    class Models:
        def generate_content(self, **kwargs):
            raise errors.APIError(code, {"error": {"message": "boom", "status": "X"}})

    backend._client = type("Stub", (), {"models": Models()})()
    with pytest.raises(LLMError) as info:
        backend.complete("q", None, {})
    assert isinstance(info.value, TransientLLMError) is transient


# --- backend selection from settings ----------------------------------------------------------


def _settings(backend: str, model: str | None = None, **overrides) -> Settings:
    return Settings(
        profile="local", llm_cache_path=None, llm={"backend": backend, "model": model}, **overrides
    )


def test_build_fake_backend() -> None:
    assert isinstance(build_backend(_settings("fake")), FakeBackend)


def test_model_is_required_for_real_backends() -> None:
    with pytest.raises(LLMError, match="LLM__MODEL"):
        build_backend(_settings("ollama", None))


def test_gemini_requires_api_key() -> None:
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        build_backend(_settings("gemini", "m", gemini_api_key=None))

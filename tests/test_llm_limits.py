"""Rate limit, daily budget, resume and structured output. No network: fake backend only."""

import logging
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from pydantic import BaseModel

from fa.cache import LLMCache
from fa.llm import (
    BudgetExceeded,
    FakeBackend,
    GeminiBackend,
    LLMClient,
    LLMError,
    RateLimited,
    TransientLLMError,
    client_from_settings,
)
from fa.llm_limits import DailyBudget, RateLimiter, limiter_for
from fa.settings import Settings


class Answer(BaseModel):
    answer: str
    refused: bool


GOOD = '{"answer": "42", "refused": false}'


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, delay: float) -> None:
        self.slept.append(delay)
        self.now += delay


# --- rate limit ------------------------------------------------------------------------------


def test_limiter_refuses_without_waiting() -> None:
    clock = FakeClock()
    limiter = RateLimiter(2, clock=clock, sleep=clock.sleep)
    limiter.acquire(wait=False)
    limiter.acquire(wait=False)
    with pytest.raises(RateLimited):
        limiter.acquire(wait=False)
    assert clock.slept == []


def test_limiter_waits_for_the_window_to_move() -> None:
    clock = FakeClock()
    limiter = RateLimiter(2, clock=clock, sleep=clock.sleep)
    limiter.acquire(wait=True)
    clock.now = 10.0
    limiter.acquire(wait=True)
    limiter.acquire(wait=True)  # the first slot frees at t = 60
    assert clock.slept == [50.0]
    assert clock.now == 60.0


def test_limiter_is_shared_per_model() -> None:
    assert limiter_for("x", "m1", 5) is limiter_for("x", "m1", 9)
    assert limiter_for("x", "m1", 5) is not limiter_for("x", "m2", 5)


def test_clients_share_the_limiter() -> None:
    clock = FakeClock()
    limiter = RateLimiter(1, clock=clock, sleep=clock.sleep)
    first = LLMClient(FakeBackend(), limiter=limiter, wait=False)
    second = LLMClient(FakeBackend(), limiter=limiter, wait=False)
    first.generate("a")
    with pytest.raises(RateLimited):
        second.generate("b")


def test_api_mode_does_not_retry_or_sleep() -> None:
    slept: list[float] = []
    backend = FakeBackend(fail_times=1)
    client = LLMClient(backend, sleep=slept.append, wait=False)
    with pytest.raises(TransientLLMError):
        client.generate("q")
    assert (backend.calls, slept) == (1, [])


def test_backoff_has_jitter() -> None:
    slept: list[float] = []
    client = LLMClient(
        FakeBackend(fail_times=2), backoff_base_s=1.0, sleep=slept.append, rand=lambda: 1.0
    )
    client.generate("q")
    assert slept == [1.5, 3.0]


# --- daily budget ----------------------------------------------------------------------------


def test_budget_blocks_and_counts_retries(tmp_path: Path) -> None:
    budget = DailyBudget(3, "m", tmp_path / "c.sqlite")
    client = LLMClient(FakeBackend(fail_times=1), budget=budget, sleep=lambda _: None)
    client.generate("a")  # one failure and one success: two calls
    client.generate("b")
    assert budget.used() == 3
    with pytest.raises(BudgetExceeded):
        client.generate("c")


def test_budget_persists_and_resets_each_day(tmp_path: Path) -> None:
    day = ["2026-01-01"]
    path = tmp_path / "c.sqlite"
    DailyBudget(1, "m", path, today=lambda: day[0]).consume()
    again = DailyBudget(1, "m", path, today=lambda: day[0])
    with pytest.raises(BudgetExceeded):
        again.consume()
    day[0] = "2026-01-02"
    again.consume()
    assert again.used() == 1


def test_budget_in_memory_without_cache_file() -> None:
    budget = DailyBudget(1, "m")
    budget.consume()
    with pytest.raises(BudgetExceeded):
        budget.consume()


def test_cached_answers_cost_nothing(tmp_path: Path) -> None:
    budget = DailyBudget(1, "m", tmp_path / "c.sqlite")
    client = LLMClient(FakeBackend(), cache=LLMCache(tmp_path / "c.sqlite"), budget=budget)
    assert client.generate("a") == client.generate("a")
    assert budget.used() == 1


# --- resume and structured output ------------------------------------------------------------


def test_interrupted_run_resumes_from_the_cache(tmp_path: Path) -> None:
    cache = tmp_path / "c.sqlite"
    first = LLMClient(FakeBackend(), cache=LLMCache(cache), budget=DailyBudget(2, "m", cache))
    with pytest.raises(BudgetExceeded):
        for prompt in ["a", "b", "c"]:
            first.generate(prompt)
    backend = FakeBackend()
    second = LLMClient(backend, cache=LLMCache(cache))
    assert [second.generate(p) for p in ["a", "b", "c"]] == ["echo: a", "echo: b", "echo: c"]
    assert backend.calls == 1  # only "c" was missing


def test_structured_answer_is_validated() -> None:
    result = LLMClient(FakeBackend(replies=[GOOD])).generate_structured("q", Answer)
    assert result.value == Answer(answer="42", refused=False)
    assert not result.parse_error
    assert result.completion.calls == 1


def test_json_in_a_code_fence_is_accepted() -> None:
    backend = FakeBackend(replies=[f"```json\n{GOOD}\n```"])
    assert LLMClient(backend).generate_structured("q", Answer).value is not None


def test_invalid_json_is_asked_once_more(tmp_path: Path) -> None:
    backend = FakeBackend(replies=["not json", GOOD])
    client = LLMClient(backend, cache=LLMCache(tmp_path / "c.sqlite"))
    result = client.generate_structured("q", Answer)
    assert result.value is not None
    assert (backend.calls, result.completion.calls) == (2, 2)
    cached = client.generate_structured("q", Answer)
    assert cached.value == result.value
    assert cached.completion.cached
    assert cached.completion.input_tokens == result.completion.input_tokens
    assert backend.calls == 2


def test_twice_invalid_is_a_cached_parse_error(tmp_path: Path) -> None:
    backend = FakeBackend(replies=['{"answer": 1}'])
    client = LLMClient(backend, cache=LLMCache(tmp_path / "c.sqlite"))
    assert client.generate_structured("q", Answer).parse_error
    assert client.generate_structured("q", Answer).parse_error
    assert backend.calls == 2


def test_schema_is_part_of_the_cache_key(tmp_path: Path) -> None:
    backend = FakeBackend(replies=[GOOD])
    client = LLMClient(backend, cache=LLMCache(tmp_path / "c.sqlite"))
    client.generate("q")
    client.generate_structured("q", Answer)
    assert backend.calls == 2


def test_old_cache_file_gets_the_new_column(tmp_path: Path) -> None:
    path = tmp_path / "old.sqlite"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "CREATE TABLE llm_cache (key TEXT PRIMARY KEY, value TEXT NOT NULL, "
            "created_at REAL NOT NULL)"
        )
        conn.execute("INSERT INTO llm_cache VALUES ('k', 'v', 0)")
    cache = LLMCache(path)
    assert cache.get_entry("k") == ("v", {})
    cache.set("k2", "v2", {"calls": 1})
    assert cache.get_entry("k2") == ("v2", {"calls": 1})


# --- gemini: rate limit answers, structured output and keys, with a stubbed SDK client -------

KEY = "not-a-real-key-123"


def _gemini(generate_content) -> GeminiBackend:
    backend = GeminiBackend("gemini-test", api_key=KEY, timeout_s=1)
    models = type("Models", (), {"generate_content": staticmethod(generate_content)})()
    backend._client = type("Stub", (), {"models": models})()
    return backend


def test_repeated_429_fails_cleanly_without_leaking_the_key(
    caplog: pytest.LogCaptureFixture,
) -> None:
    errors = pytest.importorskip("google.genai.errors")

    def raise_429(**kwargs):
        raise errors.APIError(429, {"error": {"message": f"quota for {KEY}", "status": "X"}})

    client = LLMClient(_gemini(raise_429), max_retries=2, sleep=lambda _: None)
    with caplog.at_level(logging.WARNING), pytest.raises(LLMError) as info:
        client.generate("q")
    assert "429" in str(info.value)
    assert KEY not in str(info.value)
    assert KEY not in caplog.text
    assert info.value.__cause__ is None


def test_gemini_is_asked_for_the_schema() -> None:
    pytest.importorskip("google.genai")
    seen: dict = {}

    def generate_content(**kwargs):
        seen.update(kwargs)
        usage = type("Usage", (), {"prompt_token_count": 7, "candidates_token_count": 3})()
        return type("Response", (), {"text": GOOD, "usage_metadata": usage})()

    client = LLMClient(_gemini(generate_content))
    result = client.generate_structured("q", Answer, params={"temperature": 0})
    config = seen["config"]
    assert config.response_mime_type == "application/json"
    assert config.response_schema is Answer
    assert config.temperature == 0
    assert (result.completion.input_tokens, result.completion.output_tokens) == (7, 3)


def test_client_from_settings_applies_the_limits(tmp_path: Path) -> None:
    settings = Settings(
        profile="local",
        llm_cache_path=tmp_path / "c.sqlite",
        llm={"backend": "ollama", "model": "m-limits", "rpm": 3, "daily_budget": 9},
    )
    client = client_from_settings(settings, wait=False)
    assert (client.limiter.rpm, client.budget.limit, client.wait) == (3, 9, False)

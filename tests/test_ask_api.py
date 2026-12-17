"""`/v1/ask`: validation, degraded paths, limits and cache. Fake backend only."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from fa.api import main as api
from fa.llm import FakeBackend, LLMClient
from fa.llm_limits import BudgetExceeded, RateLimited
from fa.rag.schemas import Passage
from fa.settings import Settings

ANSWER = '{"answer": "Revenue was 5 million.", "citations": [1, 9], "refused": false}'


class StubSearch:
    corpora = {"qonto": None, "financebench": None, "sujet": None}


class Pipeline(api.AskService):
    """The real service, with retrieval replaced by one fixed passage."""

    def _pipeline(self, search):
        pipeline = super()._pipeline(search)
        passage = Passage(doc_id="d", text="Revenue was 5 million.", url="https://x/faq")
        pipeline.retrieve = lambda question, corpus, k=None: ([passage], {"search": 1.0})
        return pipeline


def client_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, llm: LLMClient | None, **overrides: Any
) -> TestClient:
    settings = Settings(profile="demo", artifacts_dir=tmp_path, llm_cache_path=None, **overrides)
    monkeypatch.setattr(api, "make_llm", lambda s: llm)
    monkeypatch.setattr(api, "AskService", Pipeline)
    return TestClient(api.create_app(settings, loader=lambda s: {"service": StubSearch()}))


def fake(*replies: str, **kwargs: Any) -> LLMClient:
    return LLMClient(FakeBackend(replies=list(replies), **kwargs), wait=False)


@pytest.fixture
def ask(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator:
    clients = []

    def post(llm: LLMClient | None, body: dict | None = None, **overrides: Any):
        client = client_for(tmp_path, monkeypatch, llm, **overrides)
        client.__enter__()
        clients.append(client)
        for _ in range(100):
            if client.get("/ready").status_code == 200:
                break
        return client.post("/v1/ask", json=body or {"question": "Revenue?", "corpus": "qonto"})

    yield post
    for client in clients:
        client.__exit__(None, None, None)


def test_an_answer_keeps_only_valid_citations(ask) -> None:
    body = ask(fake(ANSWER)).json()
    assert body["answer"] == "Revenue was 5 million."
    assert [c["n"] for c in body["citations"]] == [1]
    assert body["grounded"] is True
    assert body["degraded"] is False
    assert body["passages"][0]["url"] == "https://x/faq"


@pytest.mark.parametrize(
    "body",
    [
        {"question": "", "corpus": "qonto"},
        {"question": "   ", "corpus": "qonto"},
        {"question": "x" * 601, "corpus": "qonto"},
        {"question": "q", "corpus": "fiqa"},
        {"question": "q", "corpus": "qonto", "k": 9},
    ],
)
def test_invalid_requests_are_rejected(ask, body: dict) -> None:
    assert ask(fake(ANSWER), body).status_code == 422


def test_without_generation_the_passages_come_back_alone(ask) -> None:
    body = ask(None, {"question": "q", "corpus": "qonto", "generate": False}).json()
    assert (body["answer"], body["degraded"]) == (None, False)
    assert len(body["passages"]) == 1


class Failing(FakeBackend):
    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error = error

    def complete(self, *args: Any, **kwargs: Any):
        raise self.error


@pytest.mark.parametrize(
    ("llm", "reason"),
    [
        (None, "llm_not_configured"),
        (LLMClient(Failing(BudgetExceeded("none left")), wait=False), "budget_exhausted"),
        (LLMClient(Failing(RateLimited("wait")), wait=False), "rate_limited"),
        (LLMClient(Failing(TimeoutError()), wait=False), "llm_error"),
        (fake("not json", "not json"), "unreadable_answer"),
    ],
)
def test_every_llm_failure_degrades_without_a_500(ask, llm, reason: str) -> None:
    response = ask(llm)
    assert response.status_code == 200
    body = response.json()
    assert (body["degraded"], body["degraded_reason"], body["answer"]) == (True, reason, None)
    assert len(body["passages"]) == 1


def test_the_per_ip_limit_applies(ask, tmp_path: Path, monkeypatch) -> None:
    client = client_for(tmp_path, monkeypatch, None, ask_rate_limit="2/minute")
    with client:
        body = {"question": "q", "corpus": "qonto", "generate": False}
        codes = [client.post("/v1/ask", json=body).status_code for _ in range(3)]
    assert codes[-1] == 429


def test_the_same_question_is_answered_from_the_cache(tmp_path: Path, monkeypatch) -> None:
    backend = FakeBackend(replies=[ANSWER])
    client = client_for(tmp_path, monkeypatch, LLMClient(backend, wait=False))
    with client:
        for _ in range(100):
            if client.get("/ready").status_code == 200:
                break
        for question in ("Revenue?", "  revenue?  "):
            client.post("/v1/ask", json={"question": question, "corpus": "qonto"})
    assert backend.calls == 1


def test_the_examples_come_from_the_artifacts(tmp_path: Path, monkeypatch) -> None:
    client = client_for(tmp_path, monkeypatch, None)
    assert client.get("/v1/examples").json() == []
    (tmp_path / "examples.json").write_text('[{"question": "q"}]', encoding="utf-8")
    assert client.get("/v1/examples").json() == [{"question": "q"}]
    assert "Gemini" in client.get("/").text

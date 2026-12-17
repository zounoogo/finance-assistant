from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from fa.rag.schemas import Citation, Passage


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ReadyResponse(BaseModel):
    status: Literal["loading", "ready", "unavailable", "failed"]
    reason: str | None = None


class SearchHit(BaseModel):
    rank: int
    doc_id: str
    score: float
    text: str


class SearchResponse(BaseModel):
    request_id: str
    corpus: str
    mode: str
    results: list[SearchHit]
    latency_ms: dict[str, float]
    version: str


class VersionResponse(BaseModel):
    git_sha: str
    profile: str
    artifacts: dict[str, Any]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=600)
    corpus: Literal["financebench", "qonto", "sujet"]
    k: int = Field(default=5, ge=1, le=8)
    generate: bool = True

    @field_validator("question")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("the question is blank")
        return value


class AskResponse(BaseModel):
    """`answer` is None without generation (`generate: false` or degraded mode)."""

    request_id: str
    answer: str | None
    refused: bool
    citations: list[Citation]
    grounded: bool | None
    ungrounded_numbers: list[str]
    degraded: bool
    degraded_reason: str | None
    passages: list[Passage]
    latency_ms: dict[str, float]
    version: str

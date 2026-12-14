from typing import Any, Literal

from pydantic import BaseModel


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

from typing import Any, Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ReadyResponse(BaseModel):
    status: Literal["loading", "ready", "unavailable", "failed"]
    reason: str | None = None


class VersionResponse(BaseModel):
    git_sha: str
    profile: str
    artifacts: dict[str, Any]

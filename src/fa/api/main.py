"""FastAPI application.

Run with ``uvicorn --factory fa.api.main:create_app``: nothing is loaded at import time.
Behind a proxy (Render), start uvicorn with ``--proxy-headers --forwarded-allow-ips="*"`` so that
the client IP used by the rate limiter comes from X-Forwarded-For.
"""

import logging
import os
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

from fa import __version__
from fa.api.log_config import configure_logging
from fa.api.schemas import HealthResponse, ReadyResponse, VersionResponse
from fa.api.state import ArtifactState, Loader, load_artifacts, start_loading
from fa.settings import Settings, get_settings

logger = logging.getLogger("fa.api")
REQUEST_ID_HEADER = "X-Request-ID"
_SAFE_REQUEST_ID = re.compile(r"[A-Za-z0-9-]{1,64}")


def resolve_git_sha(env: Mapping[str, str] = os.environ) -> str:
    """RENDER_GIT_COMMIT (set by Render), else GIT_SHA, else "dev"."""
    return env.get("RENDER_GIT_COMMIT") or env.get("GIT_SHA") or "dev"


def create_app(settings: Settings | None = None, loader: Loader = load_artifacts) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    state = ArtifactState()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        start_loading(state, loader, settings)
        yield

    app = FastAPI(title="finance-assistant", version=__version__, lifespan=lifespan)
    app.state.settings = settings
    app.state.artifacts = state
    app.state.git_sha = resolve_git_sha()

    limiter = Limiter(key_func=get_remote_address, default_limits=[settings.rate_limit])
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    app.add_middleware(SlowAPIMiddleware)
    app.middleware("http")(_log_requests)  # added last = outermost: logs 429s too

    _add_routes(app, limiter, state)
    return app


def _add_routes(app: FastAPI, limiter: Limiter, state: ArtifactState) -> None:
    @app.get("/health", response_model=HealthResponse)
    @limiter.exempt  # polled by Render's health check
    async def health(request: Request) -> HealthResponse:
        return HealthResponse()

    @app.get("/ready", response_model=ReadyResponse, responses={503: {"model": ReadyResponse}})
    @limiter.exempt
    async def ready(request: Request) -> JSONResponse:
        status, reason, _ = state.snapshot()
        body = ReadyResponse(status=status, reason=reason)
        return JSONResponse(body.model_dump(), status_code=200 if status == "ready" else 503)

    @app.get("/version", response_model=VersionResponse)
    async def version(request: Request) -> VersionResponse:
        _, _, info = state.snapshot()
        return VersionResponse(
            git_sha=request.app.state.git_sha,
            profile=request.app.state.settings.profile,
            artifacts=info,
        )


async def _log_requests(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    incoming = request.headers.get(REQUEST_ID_HEADER, "")
    request_id = incoming if _SAFE_REQUEST_ID.fullmatch(incoming) else uuid.uuid4().hex
    request.state.request_id = request_id
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers[REQUEST_ID_HEADER] = request_id
        return response
    finally:
        logger.info(
            "request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": status,
                "latency_ms": round((time.perf_counter() - start) * 1000, 2),
            },
        )

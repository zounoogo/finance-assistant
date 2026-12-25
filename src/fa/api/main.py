"""FastAPI application.

Run with ``uvicorn --factory fa.api.main:create_app``: nothing is loaded at import time.
Behind a proxy (Render), start uvicorn with ``--proxy-headers --forwarded-allow-ips="*"`` so that
the client IP used by the rate limiter comes from X-Forwarded-For.
"""

import json
import logging
import os
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

from fa import __version__
from fa.api.ask import PASSAGE_CHARS, AskService, Outcome, make_llm
from fa.api.log_config import configure_logging
from fa.api.schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
    ReadyResponse,
    SearchHit,
    SearchResponse,
    VersionResponse,
)
from fa.api.state import ArtifactState, Loader, load_runtime, start_loading
from fa.settings import Settings, get_settings

logger = logging.getLogger("fa.api")
REQUEST_ID_HEADER = "X-Request-ID"
_SAFE_REQUEST_ID = re.compile(r"[A-Za-z0-9-]{1,64}")
_LONG_DIGITS = re.compile(r"\d{8,}")
_PAGE = Path(__file__).parent / "static" / "index.html"
LOGGED_QUERY_CHARS = 100
LOGGED_QUESTION_CHARS = 80
TEXT_CHARS = 500


def mask_query(query: str) -> str:
    """What may be logged: long digit runs (accounts, cards) masked, then truncated."""
    return _LONG_DIGITS.sub("********", query)[:LOGGED_QUERY_CHARS]


def resolve_git_sha(env: Mapping[str, str] = os.environ) -> str:
    """RENDER_GIT_COMMIT (set by Render), else GIT_SHA, else "dev"."""
    return env.get("RENDER_GIT_COMMIT") or env.get("GIT_SHA") or "dev"


def create_app(settings: Settings | None = None, loader: Loader = load_runtime) -> FastAPI:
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
    _add_search_routes(app, state)
    _add_ask_routes(app, limiter, state, AskService(settings, make_llm(settings)), settings)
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


def _add_search_routes(app: FastAPI, state: ArtifactState) -> None:
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def page(request: Request) -> str:
        return _PAGE.read_text(encoding="utf-8")

    @app.get("/v1/search", response_model=SearchResponse)
    def search(  # sync: runs in the thread pool, so /health keeps answering
        request: Request,
        q: Annotated[str, Query(min_length=1, max_length=512)],
        corpus: Literal["fiqa", "sujet"],
        k: Annotated[int, Query(ge=1, le=20)] = 5,
        mode: Literal["bm25", "dense", "hybrid"] = "hybrid",
    ) -> SearchResponse:
        service = state.service
        if service is None:
            raise HTTPException(503, "search is not ready")
        result = service.search(q, corpus, mode, k)
        logger.info(
            "search",
            extra={
                "request_id": request.state.request_id,
                "query": mask_query(q),
                "corpus": corpus,
                "mode": mode,
            },
        )
        hits = [
            SearchHit(rank=h.rank, doc_id=h.doc_id, score=h.score, text=h.text[:TEXT_CHARS])
            for h in result.hits
        ]
        return SearchResponse(
            request_id=request.state.request_id,
            corpus=corpus,
            mode=mode,
            results=hits,
            latency_ms={k: round(v, 2) for k, v in result.latency_ms.items()},
            version=__version__,
        )


def _ask_response(request_id: str, outcome: Outcome) -> AskResponse:
    result = outcome.result
    passages = [p.model_copy(update={"text": p.text[:PASSAGE_CHARS]}) for p in outcome.passages]
    return AskResponse(
        request_id=request_id,
        answer=None if result is None else result.answer,
        refused=False if result is None else result.refused,
        citations=[] if result is None else result.citations,
        grounded=None if result is None else result.grounded,
        ungrounded_numbers=[] if result is None else result.ungrounded_numbers,
        degraded=outcome.degraded_reason is not None,
        degraded_reason=outcome.degraded_reason,
        passages=passages,
        latency_ms={k: round(v, 2) for k, v in outcome.latency_ms.items()},
        version=__version__,
    )


EXAMPLES_FILE = "examples.json"


def read_examples(artifacts_dir: Path) -> list[dict]:
    """Precomputed answers (pipelines/precompute_examples.py): they work without any quota."""
    path = artifacts_dir / EXAMPLES_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []


def _add_ask_routes(
    app: FastAPI, limiter: Limiter, state: ArtifactState, ask: AskService, settings: Settings
) -> None:
    @app.get("/v1/examples")
    async def examples(request: Request) -> list[dict]:
        return read_examples(settings.artifacts_dir)

    @app.post("/v1/ask", response_model=AskResponse)
    @limiter.limit(settings.ask_rate_limit)
    def ask_route(request: Request, body: AskRequest) -> AskResponse:  # sync: thread pool
        service = state.service
        if service is None or body.corpus not in service.corpora:
            raise HTTPException(503, f"corpus {body.corpus!r} is not ready")
        outcome = ask.ask(service, body.question, body.corpus, body.k, body.generate)
        result = outcome.result
        logger.info(
            "ask",
            extra={
                "request_id": request.state.request_id,
                "question": mask_query(body.question)[:LOGGED_QUESTION_CHARS],
                "corpus": body.corpus,
                "degraded_reason": outcome.degraded_reason,
                "input_tokens": None if result is None else result.input_tokens,
                "output_tokens": None if result is None else result.output_tokens,
                "stages_ms": {k: round(v, 2) for k, v in outcome.latency_ms.items()},
            },
        )
        return _ask_response(request.state.request_id, outcome)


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

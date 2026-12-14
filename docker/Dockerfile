# syntax=docker/dockerfile:1
# Runtime image for Render (Free: 512 MB RAM, 0.1 CPU). No torch, no sentence-transformers.
#
#   docker build -f docker/Dockerfile -t finance-assistant .                             # release
#   docker build -f docker/Dockerfile --build-arg ARTIFACTS_SOURCE=local -t finance-assistant .
#
# ARTIFACTS_SOURCE=release downloads the files listed in artifacts.lock.json (sha256 checked);
# ARTIFACTS_SOURCE=local copies ./artifacts from the build context and verifies it the same way.

ARG PYTHON_IMAGE=python:3.12-slim
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.15
ARG ARTIFACTS_SOURCE=release

FROM ${UV_IMAGE} AS uv

# ---------------------------------------------------------------- builder: runtime deps only
FROM ${PYTHON_IMAGE} AS builder
COPY --from=uv /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
# Dependencies first (cached layer), without any dependency group (no dev, ml, llm).
RUN uv sync --frozen --no-default-groups --no-install-project
COPY src ./src
RUN uv sync --frozen --no-default-groups --no-editable

# ---------------------------------------------------------------- artifacts
FROM builder AS artifacts-release
COPY artifacts.lock.json ./
RUN mkdir -p /artifacts \
    && /app/.venv/bin/python -m fa.artifacts download --lock artifacts.lock.json --dest /artifacts

FROM builder AS artifacts-local
COPY artifacts.lock.json ./
COPY artifacts/serve/ /artifacts/
RUN rm -rf /artifacts/_release \
    && /app/.venv/bin/python -m fa.artifacts verify --lock artifacts.lock.json --dest /artifacts

FROM artifacts-${ARTIFACTS_SOURCE} AS artifacts

# ---------------------------------------------------------------- runtime
FROM ${PYTHON_IMAGE} AS runtime
ARG GIT_SHA=dev
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY configs ./configs
COPY artifacts.lock.json ./
COPY --from=artifacts /artifacts ./artifacts
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PROFILE=demo \
    CONFIG_DIR=/app/configs \
    ARTIFACTS_DIR=/app/artifacts \
    ARTIFACTS_LOCK=/app/artifacts.lock.json \
    GIT_SHA=${GIT_SHA}
USER app
EXPOSE 10000
# One worker (512 MB). Proxy headers: the rate limiter must see the client IP, not Render's proxy.
CMD ["sh", "-c", "exec uvicorn --factory fa.api.main:create_app --host 0.0.0.0 --port ${PORT:-10000} --workers 1 --proxy-headers --forwarded-allow-ips='*' --no-access-log"]

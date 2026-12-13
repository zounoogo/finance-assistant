"""Artifact loading state, filled by a background thread so that /health answers immediately."""

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from fa.artifacts import ArtifactLock, load_lock
from fa.settings import Settings

logger = logging.getLogger(__name__)

Status = Literal["loading", "ready", "unavailable", "failed"]
Loader = Callable[[Settings], dict[str, Any]]


class NoArtifactsError(RuntimeError):
    """The lock lists no artifacts: the API runs without them (/ready stays 503)."""


@dataclass
class ArtifactState:
    status: Status = "loading"
    reason: str | None = "loading artifacts"
    info: dict[str, Any] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def set(self, status: Status, reason: str | None, info: dict[str, Any] | None = None) -> None:
        with self._lock:
            self.status, self.reason = status, reason
            if info is not None:
                self.info = info

    def snapshot(self) -> tuple[Status, str | None, dict[str, Any]]:
        with self._lock:
            return self.status, self.reason, dict(self.info)


def read_lock(path: Path) -> ArtifactLock:
    if not path.is_file():
        raise NoArtifactsError(f"{path} not found")
    lock = load_lock(path)
    if not lock.files:
        raise NoArtifactsError(f"{path} lists no artifacts")
    return lock


def load_artifacts(settings: Settings) -> dict[str, Any]:
    """Check that every locked artifact is on disk and return what /version reports.

    Hashes are checked when the Docker image is built (``python -m fa.artifacts download``), not at
    startup, which would be slow on 0.1 CPU. Loading the indexes and the encoder in memory is added
    with the search endpoint (step 1.10).
    """
    lock = read_lock(settings.artifacts_lock)
    missing = [f.path for f in lock.files if not (settings.artifacts_dir / f.path).is_file()]
    if missing:
        raise FileNotFoundError(f"missing artifacts in {settings.artifacts_dir}: {missing}")
    return {"version": lock.version, "files": {f.name: f.sha256 for f in lock.files}}


def run_loader(state: ArtifactState, loader: Loader, settings: Settings) -> None:
    try:
        info = loader(settings)
    except NoArtifactsError as exc:
        logger.warning("starting without artifacts: %s", exc)
        state.set("unavailable", str(exc), {})
    except Exception as exc:
        logger.exception("artifact loading failed")
        state.set("failed", f"{type(exc).__name__}: {exc}", {})
    else:
        logger.info("artifacts loaded", extra={"artifacts_version": info.get("version")})
        state.set("ready", None, info)


def start_loading(state: ArtifactState, loader: Loader, settings: Settings) -> threading.Thread:
    thread = threading.Thread(
        target=run_loader, args=(state, loader, settings), name="artifact-loader", daemon=True
    )
    thread.start()
    return thread

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from fa.api.log_config import JsonFormatter
from fa.api.main import create_app, resolve_git_sha
from fa.api.state import NoArtifactsError, load_artifacts
from fa.settings import Settings


@pytest.fixture(autouse=True)
def no_git_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("RENDER_GIT_COMMIT", "GIT_SHA"):
        monkeypatch.delenv(var, raising=False)


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    return Settings(
        profile="local",
        artifacts_dir=tmp_path / "artifacts",
        artifacts_lock=tmp_path / "artifacts.lock.json",
        **overrides,
    )


def _ready_loader(settings: Settings) -> dict[str, Any]:
    return {"version": "v-test", "files": {"bm25": "abc"}}


def _wait_for(client: TestClient, path: str, status: int, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while client.get(path).status_code != status:
        assert time.monotonic() < deadline, f"{path} never returned {status}"
        time.sleep(0.01)


# --- /health and /ready -----------------------------------------------------------------------


def test_health_and_ready_while_loading_then_ready(tmp_path: Path) -> None:
    release = threading.Event()

    def slow_loader(settings: Settings) -> dict[str, Any]:
        assert release.wait(timeout=5)
        return _ready_loader(settings)

    with TestClient(create_app(_settings(tmp_path), loader=slow_loader)) as client:
        assert client.get("/health").json() == {"status": "ok"}
        loading = client.get("/ready")
        assert loading.status_code == 503
        assert loading.json()["status"] == "loading"
        release.set()
        _wait_for(client, "/ready", 200)
        assert client.get("/ready").json() == {"status": "ready", "reason": None}


def test_no_artifacts_mode_with_empty_lock(tmp_path: Path) -> None:
    (tmp_path / "artifacts.lock.json").write_text(
        json.dumps({"version": None, "files": []}), encoding="utf-8"
    )
    with TestClient(create_app(_settings(tmp_path))) as client:
        assert client.get("/health").status_code == 200
        _wait_for(client, "/ready", 503)
        _wait_for_status(client, "unavailable")
        assert "lists no artifacts" in client.get("/ready").json()["reason"]


def test_loader_crash_gives_503_failed(tmp_path: Path) -> None:
    def broken_loader(settings: Settings) -> dict[str, Any]:
        raise OSError("disk on fire")

    with TestClient(create_app(_settings(tmp_path), loader=broken_loader)) as client:
        _wait_for_status(client, "failed")
        body = client.get("/ready").json()
        assert "disk on fire" in body["reason"]
        assert client.get("/health").status_code == 200


def _wait_for_status(client: TestClient, status: str, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while client.get("/ready").json()["status"] != status:
        assert time.monotonic() < deadline, f"/ready never reached {status}"
        time.sleep(0.01)


# --- default loader ---------------------------------------------------------------------------


def test_load_artifacts_missing_or_empty_lock(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    with pytest.raises(NoArtifactsError, match="not found"):
        load_artifacts(settings)
    settings.artifacts_lock.write_text('{"version": "x", "files": []}', encoding="utf-8")
    with pytest.raises(NoArtifactsError, match="lists no artifacts"):
        load_artifacts(settings)


def test_load_artifacts_checks_files_on_disk(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    sha = "a" * 64
    entry = {"name": "bm25", "path": "fiqa/bm25.bin", "url": "http://x/b", "sha256": sha, "size": 1}
    lock = {"version": "v1", "files": [entry]}
    settings.artifacts_lock.write_text(json.dumps(lock), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="fiqa/bm25.bin"):
        load_artifacts(settings)
    (settings.artifacts_dir / "fiqa").mkdir(parents=True)
    (settings.artifacts_dir / "fiqa" / "bm25.bin").write_bytes(b"x")
    assert load_artifacts(settings) == {"version": "v1", "files": {"bm25": sha}}


# --- /version ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"RENDER_GIT_COMMIT": "render-sha", "GIT_SHA": "git-sha"}, "render-sha"),
        ({"RENDER_GIT_COMMIT": "", "GIT_SHA": "git-sha"}, "git-sha"),
        ({}, "dev"),
    ],
)
def test_resolve_git_sha(env: dict[str, str], expected: str) -> None:
    assert resolve_git_sha(env) == expected


def test_version_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_SHA", "abc123")
    settings = _settings(tmp_path, index_type="sq8")
    with TestClient(create_app(settings, loader=_ready_loader)) as client:
        _wait_for(client, "/ready", 200)
        assert client.get("/version").json() == {
            "git_sha": "abc123",
            "profile": "local",
            "artifacts": {"version": "v-test", "files": {"bm25": "abc"}},
        }


def test_version_without_artifacts(tmp_path: Path) -> None:
    with TestClient(create_app(_settings(tmp_path))) as client:
        _wait_for_status(client, "unavailable")
        assert client.get("/version").json() == {
            "git_sha": "dev",
            "profile": "local",
            "artifacts": {},
        }


# --- request id, logs and rate limit ----------------------------------------------------------


def test_request_id_header_generated_or_propagated(tmp_path: Path) -> None:
    with TestClient(create_app(_settings(tmp_path), loader=_ready_loader)) as client:
        generated = client.get("/health").headers["X-Request-ID"]
        assert len(generated) == 32
        echoed = client.get("/health", headers={"X-Request-ID": "my-id-1"})
        assert echoed.headers["X-Request-ID"] == "my-id-1"
        unsafe = client.get("/health", headers={"X-Request-ID": "bad id\twith junk"})
        assert unsafe.headers["X-Request-ID"] != "bad id\twith junk"


def test_request_is_logged_as_json(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with TestClient(create_app(_settings(tmp_path), loader=_ready_loader)) as client:
        caplog.set_level(logging.INFO, logger="fa.api")
        client.get("/health", headers={"X-Request-ID": "log-me"})
    record = next(r for r in caplog.records if getattr(r, "request_id", None) == "log-me")
    line = json.loads(JsonFormatter().format(record))
    assert line["message"] == "request"
    assert (line["method"], line["path"], line["status"]) == ("GET", "/health", 200)
    assert isinstance(line["latency_ms"], float)


def test_rate_limit_per_ip(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path, rate_limit="2/minute"), loader=_ready_loader)
    with TestClient(app) as client:
        assert [client.get("/version").status_code for _ in range(3)] == [200, 200, 429]
        limited = client.get("/version")
        assert limited.status_code == 429
        assert "X-Request-ID" in limited.headers
        # Health and readiness probes are never limited.
        assert all(client.get("/health").status_code == 200 for _ in range(5))
        assert all(client.get("/ready").status_code == 200 for _ in range(5))

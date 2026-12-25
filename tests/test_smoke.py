"""fa.smoke against a mocked transport; sleeping is replaced so tests run instantly."""

from collections.abc import Callable

import httpx
import pytest

from fa.smoke import SmokeError, check_ask, run
from pipelines.docker_test import parse_size_mib


def _client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    return httpx.Client(base_url="http://api.test", transport=httpx.MockTransport(handler))


def _api(ready_bodies: list[dict], sha: str = "abc") -> Callable[[httpx.Request], httpx.Response]:
    ready_iter = iter(ready_bodies)
    last: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal last
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/ready":
            last = next(ready_iter, last)
            return httpx.Response(200 if last["status"] == "ready" else 503, json=last)
        if request.url.path == "/version":
            return httpx.Response(200, json={"git_sha": sha, "profile": "demo", "artifacts": {}})
        return httpx.Response(404)

    return handler


def no_sleep(_: float) -> None:
    pass


def test_waits_through_loading_until_ready() -> None:
    bodies = [{"status": "loading"}, {"status": "loading"}, {"status": "ready"}]
    report = run(_client(_api(bodies)), sleep=no_sleep, expect_sha="abc")
    assert report.checks == ["health", "ready", "version"]
    assert report.ready_status == "ready"


def test_no_artifacts_fails_unless_allowed() -> None:
    bodies = [{"status": "unavailable", "reason": "artifacts.lock.json lists no artifacts"}]
    with pytest.raises(SmokeError, match="unavailable"):
        run(_client(_api(bodies)), sleep=no_sleep)
    report = run(_client(_api(bodies)), sleep=no_sleep, allow_no_artifacts=True)
    assert report.checks[1] == "ready (no artifacts, allowed)"


def test_failed_loading_is_never_allowed() -> None:
    bodies = [{"status": "failed", "reason": "boom"}]
    with pytest.raises(SmokeError, match="failed"):
        run(_client(_api(bodies)), sleep=no_sleep, allow_no_artifacts=True)


def test_wrong_sha_fails() -> None:
    with pytest.raises(SmokeError, match="git_sha"):
        run(_client(_api([{"status": "ready"}], sha="old")), sleep=no_sleep, expect_sha="new")


def test_retries_while_service_wakes_up() -> None:
    """Render Free: the first connections fail while the service wakes up."""
    failures = {"left": 3}
    api = _api([{"status": "ready"}])

    def handler(request: httpx.Request) -> httpx.Response:
        if failures["left"]:
            failures["left"] -= 1
            raise httpx.ConnectError("waking up", request=request)
        return api(request)

    sleeps: list[float] = []
    report = run(_client(handler), sleep=sleeps.append)
    assert report.ready_status == "ready"
    assert len(sleeps) == 3


def test_gives_up_at_the_deadline() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    with pytest.raises(SmokeError, match="no answer"):
        run(_client(handler), wait_s=0, sleep=no_sleep)


def test_bad_health_fails() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="oops")

    with pytest.raises(SmokeError, match="/health: 500"):
        run(_client(handler), sleep=no_sleep)


@pytest.mark.parametrize(
    ("text", "mib"),
    [("45.3MiB", 45.3), ("512MiB", 512.0), ("1GiB", 1024.0), ("2048KiB", 2.0), ("0B", 0.0)],
)
def test_parse_docker_sizes(text: str, mib: float) -> None:
    assert parse_size_mib(text) == pytest.approx(mib)


def test_parse_docker_size_rejects_garbage() -> None:
    with pytest.raises(ValueError):
        parse_size_mib("12 parsecs")


@pytest.mark.parametrize(("page", "passes"), [(3, True), (4, False)])
def test_golden_questions_need_the_gold_page_but_accept_degraded(page: int, passes: bool) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        passage = {"doc": "A_10K", "page": 3}
        body = {"passages": [passage], "degraded": True, "degraded_reason": "budget_exhausted"}
        return httpx.Response(200, json=body)

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://test")
    cases = [{"question": "q", "corpus": "financebench", "gold": {"doc": "A_10K", "page": page}}]
    if passes:
        assert len(check_ask(client, cases)) == 1
    else:
        with pytest.raises(SmokeError, match="no passage matches"):
            check_ask(client, cases)

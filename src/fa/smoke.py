"""Smoke test against a running API (local, Docker or Render).

    python -m fa.smoke --base-url http://localhost:10000
    python -m fa.smoke --base-url https://<service>.onrender.com --expect-sha <git sha>

Checks /health, waits for /ready, checks /version. A Render Free service may be asleep: the
first request can take about a minute, so connection errors and timeouts are retried until
``--wait`` seconds have passed instead of failing at once.
``--allow-no-artifacts`` accepts an API started without artifacts (/ready answers 503
"unavailable"), which is the expected state before the first artifacts release.
Reference search queries (eval/golden/search.yaml) are added in step 1.11.
"""

import argparse
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx


class SmokeError(RuntimeError):
    pass


@dataclass
class SmokeReport:
    checks: list[str] = field(default_factory=list)
    ready_status: str | None = None
    version: dict[str, Any] = field(default_factory=dict)


def _get(client: httpx.Client, path: str, deadline: float, sleep: Callable[[float], None]):
    """GET that retries connection errors and timeouts until the deadline (service waking up)."""
    while True:
        try:
            return client.get(path)
        except (httpx.TransportError, httpx.TimeoutException) as exc:
            if time.monotonic() >= deadline:
                raise SmokeError(f"GET {path}: no answer before the deadline ({exc!r})") from exc
            sleep(2.0)


def wait_ready(
    client: httpx.Client, deadline: float, sleep: Callable[[float], None] = time.sleep
) -> dict[str, Any]:
    """Poll /ready until it leaves the 'loading' state. Returns its last JSON body."""
    while True:
        response = _get(client, "/ready", deadline, sleep)
        body = response.json()
        if body.get("status") != "loading":
            return body
        if time.monotonic() >= deadline:
            raise SmokeError(f"/ready still loading at the deadline: {body}")
        sleep(2.0)


def run(
    client: httpx.Client,
    wait_s: float = 300.0,
    allow_no_artifacts: bool = False,
    expect_sha: str | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> SmokeReport:
    report = SmokeReport()
    deadline = time.monotonic() + wait_s

    health = _get(client, "/health", deadline, sleep)
    if health.status_code != 200 or health.json() != {"status": "ok"}:
        raise SmokeError(f"/health: {health.status_code} {health.text[:200]}")
    report.checks.append("health")

    ready = wait_ready(client, deadline, sleep)
    report.ready_status = ready.get("status")
    if report.ready_status == "unavailable" and allow_no_artifacts:
        report.checks.append("ready (no artifacts, allowed)")
    elif report.ready_status != "ready":
        raise SmokeError(f"/ready: {ready}")
    else:
        report.checks.append("ready")

    version = _get(client, "/version", deadline, sleep)
    if version.status_code != 200:
        raise SmokeError(f"/version: {version.status_code} {version.text[:200]}")
    report.version = version.json()
    if expect_sha and report.version.get("git_sha") != expect_sha:
        raise SmokeError(f"/version git_sha {report.version.get('git_sha')!r} != {expect_sha!r}")
    report.checks.append("version")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m fa.smoke", description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--wait", type=float, default=300.0, help="max seconds to wait (wake-up)")
    parser.add_argument("--timeout", type=float, default=30.0, help="per-request timeout (s)")
    parser.add_argument("--allow-no-artifacts", action="store_true")
    parser.add_argument("--expect-sha", default=None)
    args = parser.parse_args(argv)

    with httpx.Client(base_url=args.base_url, timeout=args.timeout) as client:
        try:
            report = run(client, args.wait, args.allow_no_artifacts, args.expect_sha)
        except (SmokeError, httpx.HTTPError, ValueError) as exc:
            print(f"SMOKE FAILED against {args.base_url}: {exc}", file=sys.stderr)
            return 1
    print(f"SMOKE OK against {args.base_url}: {', '.join(report.checks)}")
    print(f"version: {report.version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

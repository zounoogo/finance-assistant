"""Smoke test against a running API (local, Docker or Render).

    python -m fa.smoke --base-url http://localhost:10000
    python -m fa.smoke --base-url https://<service>.onrender.com --expect-sha <git sha>

Checks /health, waits for /ready, checks /version. A Render Free service may be asleep: the
first request can take about a minute, so connection errors and timeouts are retried until
``--wait`` seconds have passed instead of failing at once.
``--allow-no-artifacts`` accepts an API started without artifacts (/ready answers 503
"unavailable"), which is the expected state before the first artifacts release.
Then the reference queries of ``--golden``: the expected document must be in the hybrid top 5.
"""

import argparse
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import yaml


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


def check_golden(client: httpx.Client, queries: list[dict[str, str]]) -> int:
    for item in queries:
        params = {"q": item["query"], "corpus": item["corpus"], "k": 5, "mode": "hybrid"}
        response = client.get("/v1/search", params=params)
        if response.status_code != 200:
            raise SmokeError(f"/v1/search: {response.status_code} {response.text[:200]}")
        found = [hit["doc_id"] for hit in response.json()["results"]]
        if item["doc_id"] not in found:
            raise SmokeError(f"golden query {item['query']!r}: {item['doc_id']} not in {found}")
    return len(queries)


def check_ask(client: httpx.Client, cases: list[dict]) -> list[str]:
    """Each golden question must get back the gold document (and page) among the passages. A
    degraded answer is accepted, with a warning: a spent quota must not fail a release."""
    warnings = []
    for item in cases:
        body = {"question": item["question"], "corpus": item["corpus"]}
        response = client.post("/v1/ask", json=body, timeout=120.0)
        if response.status_code != 200:
            raise SmokeError(f"/v1/ask: {response.status_code} {response.text[:200]}")
        data = response.json()
        found = [p for p in data["passages"] if all(p.get(k) == v for k, v in item["gold"].items())]
        if not found:
            raise SmokeError(
                f"golden question {item['question']!r}: no passage matches {item['gold']}"
            )
        if data["degraded"]:
            warnings.append(f"degraded ({data['degraded_reason']}): {item['question']!r}")
        elif data["citations"]:
            doc = item["gold"].get("doc")
            if doc and doc not in {c["doc"] for c in data["citations"]}:
                raise SmokeError(f"golden question {item['question']!r}: no citation of {doc}")
    return warnings


def run(
    client: httpx.Client,
    wait_s: float = 300.0,
    allow_no_artifacts: bool = False,
    expect_sha: str | None = None,
    sleep: Callable[[float], None] = time.sleep,
    golden: list[dict[str, str]] | None = None,
    ask: list[dict] | None = None,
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
    if golden and report.ready_status == "ready":
        report.checks.append(f"{check_golden(client, golden)} golden queries")
    if ask and report.ready_status == "ready":
        warnings = check_ask(client, ask)
        report.checks.append(f"{len(ask)} golden questions ({len(warnings)} degraded)")
        for warning in warnings:
            print(f"WARNING: {warning}", file=sys.stderr)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m fa.smoke", description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--wait", type=float, default=300.0, help="max seconds to wait (wake-up)")
    parser.add_argument("--timeout", type=float, default=30.0, help="per-request timeout (s)")
    parser.add_argument("--allow-no-artifacts", action="store_true")
    parser.add_argument("--expect-sha", default=None)
    parser.add_argument("--golden", type=Path, default=Path("eval/golden/search.yaml"))
    parser.add_argument("--golden-ask", type=Path, default=Path("eval/golden/ask.yaml"))
    args = parser.parse_args(argv)
    ask = None
    if args.golden_ask.is_file():
        ask = yaml.safe_load(args.golden_ask.read_text(encoding="utf-8"))["questions"]
    golden = None
    if args.golden.is_file():
        golden = yaml.safe_load(args.golden.read_text(encoding="utf-8"))["queries"]

    with httpx.Client(base_url=args.base_url, timeout=args.timeout) as client:
        try:
            report = run(
                client, args.wait, args.allow_no_artifacts, args.expect_sha, golden=golden, ask=ask
            )
        except (SmokeError, httpx.HTTPError, ValueError) as exc:
            print(f"SMOKE FAILED against {args.base_url}: {exc}", file=sys.stderr)
            return 1
    print(f"SMOKE OK against {args.base_url}: {', '.join(report.checks)}")
    print(f"version: {report.version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

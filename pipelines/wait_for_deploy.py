"""Poll <base-url>/version until git_sha equals the expected commit (Render deploy finished).

    python pipelines/wait_for_deploy.py --base-url $RENDER_URL --sha $SHA \
        --interval 20 --timeout 900

Errors and timeouts are expected while Render builds, swaps instances or wakes a Free service:
they are logged and polling goes on until the deadline.
"""

import argparse
import sys
import time
from collections.abc import Callable

import httpx


def current_sha(client: httpx.Client) -> str | None:
    try:
        response = client.get("/version")
        response.raise_for_status()
        return response.json().get("git_sha")
    except (httpx.HTTPError, ValueError) as exc:
        print(f"  /version not available yet: {exc!r}")
        return None


def wait_for_sha(
    client: httpx.Client,
    sha: str,
    interval_s: float,
    timeout_s: float,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    deadline = clock() + timeout_s
    while True:
        seen = current_sha(client)
        print(f"  deployed git_sha={seen!r}, waiting for {sha!r}")
        if seen == sha:
            return True
        if clock() + interval_s > deadline:
            return False
        sleep(interval_s)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--interval", type=float, default=20.0)
    parser.add_argument("--timeout", type=float, default=900.0)
    args = parser.parse_args(argv)
    with httpx.Client(base_url=args.base_url, timeout=60.0, follow_redirects=True) as client:
        ok = wait_for_sha(client, args.sha, args.interval, args.timeout)
    print("deploy OK" if ok else f"deploy NOT live after {args.timeout:.0f}s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

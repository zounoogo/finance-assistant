"""Build the runtime image and test it under Render Free limits (512 MB, 0.1 CPU).

Steps: build -> check `import torch` FAILS in the image -> run the container with
--memory=512m --cpus=0.1 -> wait for /health and /ready -> run fa.smoke -> record memory
(docker stats + cgroup peak) and OOMKilled -> write eval/results/docker_test.json -> always
remove the container.

    uv run poe docker-test                          # ARTIFACTS_SOURCE=release (default)
    uv run poe docker-test --artifacts-source local # test ./artifacts before publishing them

With an empty artifacts.lock.json the API runs without artifacts: /ready must answer 503
"unavailable" and the smoke test is run with --allow-no-artifacts.
"""

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from fa.artifacts import load_lock

CONTAINER = "fa-docker-test"
ASK_QUESTIONS = {
    "financebench": (
        "What is the FY2018 capital expenditure amount (in USD millions) for 3M?",
        "What was AMD's revenue in FY2022?",
        "Does Boeing have an improving gross margin profile as of FY2022?",
    ),
    "qonto": (
        "Comment commander une carte Qonto ?",
        "Comment fermer mon compte ?",
        "Quels sont les frais pour un virement international ?",
    ),
    "sujet": (
        "Qu'est-ce que l'effet de levier financier ?",
        "Comment se calcule le besoin en fonds de roulement ?",
        "Quel est le rôle d'un commissaire aux comptes ?",
    ),
}
_UNITS = {"B": 1, "kB": 1e3, "KiB": 1024, "MB": 1e6, "MiB": 1024**2, "GB": 1e9, "GiB": 1024**3}


def parse_size_mib(text: str) -> float:
    """'45.3MiB' -> 45.3 ; '1.2GiB' -> 1228.8 ; '512kB' -> 0.49 (docker stats formats)."""
    match = re.fullmatch(r"\s*([\d.]+)\s*([A-Za-z]+)\s*", text)
    if not match or match.group(2) not in _UNITS:
        raise ValueError(f"unrecognised size {text!r}")
    return float(match.group(1)) * _UNITS[match.group(2)] / 1024**2


def docker(*args: str, check: bool = True, capture: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["docker", *args], check=check, capture_output=capture, text=True, encoding="utf-8"
    )


def port_in_use(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def git_sha() -> str:
    result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return result.stdout.strip() or "unknown"


def build(image: str, artifacts_source: str, sha: str) -> None:
    if artifacts_source == "local":
        Path("artifacts/serve").mkdir(parents=True, exist_ok=True)
    args = ["build", "-f", "docker/Dockerfile", "-t", image]
    args += ["--build-arg", f"ARTIFACTS_SOURCE={artifacts_source}", "--build-arg", f"GIT_SHA={sha}"]
    docker(*args, ".", capture=False)


def torch_is_absent(image: str) -> bool:
    result = docker("run", "--rm", image, "python", "-c", "import torch", check=False)
    return result.returncode != 0 and "No module named 'torch'" in result.stderr


def wait_for(url: str, ok: Any, deadline: float) -> float:
    """Poll url until ok(response) is true; return the elapsed seconds since the call."""
    start = time.monotonic()
    while time.monotonic() < deadline:
        try:
            if ok(httpx.get(url, timeout=5)):
                return round(time.monotonic() - start, 2)
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise TimeoutError(f"{url} not ready before the deadline")


def memory_report() -> dict[str, Any]:
    stats = docker("stats", "--no-stream", "--format", "{{json .}}", CONTAINER).stdout
    stats = json.loads(stats)
    used, limit = (part.strip() for part in stats["MemUsage"].split("/"))
    report: dict[str, Any] = {
        "mem_usage_mib": round(parse_size_mib(used), 1),
        "mem_limit_mib": round(parse_size_mib(limit), 1),
        "mem_percent": stats["MemPerc"],
    }
    peak = docker("exec", CONTAINER, "cat", "/sys/fs/cgroup/memory.peak", check=False)
    if peak.returncode == 0 and peak.stdout.strip().isdigit():
        report["mem_peak_mib"] = round(int(peak.stdout) / 1024**2, 1)
    status = docker("exec", CONTAINER, "cat", "/proc/1/status", check=False).stdout
    for key, name in (("VmRSS", "rss_mib"), ("RssAnon", "rss_anon_mib")):
        if match := re.search(rf"{key}:\s+(\d+) kB", status):
            report[name] = round(int(match.group(1)) / 1024, 1)
    return report


def search_latency(base_url: str) -> dict[str, Any]:
    """One hybrid query per corpus, as served under the CPU limit."""
    latency = {}
    for corpus, query in (
        ("fiqa", "How are dividends taxed?"),
        ("sujet", "Quel est le résultat net ?"),
    ):
        response = httpx.get(
            f"{base_url}/v1/search", params={"q": query, "corpus": corpus}, timeout=60
        )
        latency[corpus] = response.raise_for_status().json()["latency_ms"]
    return latency


def ask_latency(base_url: str, generate: bool) -> dict[str, Any]:
    """Three /v1/ask calls per corpus: the client time and the server stages of each."""
    report = {}
    for corpus, questions in ASK_QUESTIONS.items():
        calls = []
        for question in questions:
            start = time.perf_counter()
            body = {"question": question, "corpus": corpus, "generate": generate}
            response = httpx.post(f"{base_url}/v1/ask", json=body, timeout=120).raise_for_status()
            total = round((time.perf_counter() - start) * 1000, 1)
            data = response.json()
            call = {"total_ms": total, "stages_ms": data["latency_ms"]}
            if generate:
                call["degraded_reason"] = data["degraded_reason"]
            calls.append(call)
        times = sorted(call["total_ms"] for call in calls)
        report[corpus] = {"median_ms": times[len(times) // 2], "max_ms": times[-1], "calls": calls}
    return report


def run_test(args: argparse.Namespace, report: dict[str, Any]) -> None:
    lock = load_lock(Path("artifacts.lock.json"))
    no_artifacts = not lock.files
    report.update(artifacts_version=lock.version, artifacts_files=len(lock.files))
    report["mode"] = "no-artifacts" if no_artifacts else "with-artifacts"

    build(args.image, args.artifacts_source, report["git_sha"])
    size = docker("image", "inspect", "--format", "{{.Size}}", args.image).stdout
    report["image_size_mib"] = round(int(size) / 1024**2, 1)

    report["torch_absent"] = torch_is_absent(args.image)
    if not report["torch_absent"]:
        raise AssertionError("`import torch` succeeded (or failed unexpectedly) in the image")

    if port_in_use(args.port):
        raise RuntimeError(f"port {args.port} is already in use on this machine")
    docker("rm", "-f", CONTAINER, check=False)
    llm_args = []
    if args.llm_env_file:  # nine timed answers: the demo's 5 per minute would turn some down
        llm_args = ["--env-file", str(args.llm_env_file)]
        llm_args += ["-e", "PROFILE=demo", "-e", "LLM__RPM=12"]  # the file may say otherwise
    docker(
        "run", "-d", "--name", CONTAINER,
        f"--memory={args.memory}", f"--cpus={args.cpus}",
        "-e", f"PORT={args.port}", "-p", f"{args.port}:{args.port}",
        "-e", "ASK_RATE_LIMIT=100/minute",  # the latency runs are not about the limiter
        *llm_args, args.image,
    )  # fmt: skip
    base_url = f"http://localhost:{args.port}"
    deadline = time.monotonic() + args.ready_timeout
    report["time_to_health_s"] = wait_for(f"{base_url}/health", lambda r: r.is_success, deadline)
    report["time_to_ready_s"] = wait_for(
        f"{base_url}/ready", lambda r: r.json().get("status") != "loading", deadline
    )
    report["ready"] = httpx.get(f"{base_url}/ready", timeout=5).json()

    smoke = [sys.executable, "-m", "fa.smoke", "--base-url", base_url, "--wait", "60"]
    smoke += ["--expect-sha", report["git_sha"]]
    if no_artifacts:
        smoke.append("--allow-no-artifacts")
    else:
        smoke += ["--golden-ask", "eval/golden/ask.yaml"]
    result = subprocess.run(smoke, capture_output=True, text=True, encoding="utf-8")
    print(result.stdout + result.stderr, end="")
    report["smoke_ok"] = result.returncode == 0
    if not report["smoke_ok"]:
        raise AssertionError("smoke test failed")

    if not no_artifacts:
        report["search_latency_ms"] = search_latency(base_url)
        report["ask_without_llm"] = ask_latency(base_url, generate=False)
        if args.llm_env_file:  # local measure only: CI never calls a language model
            report["ask_with_llm"] = ask_latency(base_url, generate=True)
    report.update(memory_report())
    state = json.loads(docker("inspect", "--format", "{{json .State}}", CONTAINER).stdout)
    report["oom_killed"] = state["OOMKilled"]
    report["container_running"] = state["Running"]
    if state["OOMKilled"] or not state["Running"]:
        raise AssertionError(f"container state: {state}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--artifacts-source",
        choices=["release", "local"],
        default=os.environ.get("ARTIFACTS_SOURCE", "release"),
    )
    parser.add_argument("--image", default="finance-assistant:docker-test")
    parser.add_argument("--port", type=int, default=10000)
    parser.add_argument("--memory", default="512m")
    parser.add_argument("--cpus", default="0.1")
    parser.add_argument("--ready-timeout", type=float, default=300.0)
    parser.add_argument("--report", type=Path, default=Path("eval/results/docker_test.json"))
    parser.add_argument(
        "--llm-env-file", type=Path, help="pass the key to the container and time real answers"
    )
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--"]:  # poe forwards the separator
        argv = argv[1:]
    args = parser.parse_args(argv)

    report: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "artifacts_source": args.artifacts_source,
        "limits": {"memory": args.memory, "cpus": args.cpus},
    }
    try:
        run_test(args, report)
        report["success"] = True
    except Exception as exc:
        report["success"] = False
        report["error"] = f"{type(exc).__name__}: {exc}"
        logs = docker("logs", "--tail", "40", CONTAINER, check=False)
        print(logs.stdout + logs.stderr, file=sys.stderr)
    finally:
        docker("rm", "-f", CONTAINER, check=False)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))
    print(f"\nDOCKER TEST {'PASSED' if report['success'] else 'FAILED'} -> {args.report}")
    return 0 if report["success"] else 1


if __name__ == "__main__":
    sys.exit(main())

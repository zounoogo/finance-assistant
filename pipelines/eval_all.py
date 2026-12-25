"""Run the whole generation evaluation unattended and resume it after any interruption.

    uv run poe eval-all                 # dev, then the demo row, then test; waits for quotas
    uv run poe eval-all -- --detach     # same, in a process that outlives the terminal
    uv run poe eval-all -- --status     # where it is

Every model call is cached, so stopping this program (or the machine) costs nothing: the same
command carries on. The state is in `data/rag_runs/eval_all.json`, the log in
`data/rag_runs/eval_all.log`. Create `data/rag_runs/HOLD` to stop before the next stage (the test
split is never started while it exists). The judge falls back to `judge_fallback` after
JUDGE_PATIENCE_S without progress.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fa.settings import Settings
from pipelines.rag_eval import CONFIG_NAMES

RUNS = Path("data/rag_runs")
STATE, LOG, HOLD, LOCK = (
    RUNS / n for n in ("eval_all.json", "eval_all.log", "HOLD", "eval_all.lock")
)
RESULTS = Path("eval/results")
STAGES = (("dev", CONFIG_NAMES), ("dev", ("demo",)), ("test", CONFIG_NAMES))
RESET_HOUR_UTC = 8  # Pacific midnight in winter; the quotas of the project restart then
JUDGE_PATIENCE_S = 3 * 3600  # without any new judged answer, once every answer is generated
RETRY_S = 600


def next_reset(now: datetime) -> datetime:
    reset = now.replace(hour=RESET_HOUR_UTC, minute=1, second=0, microsecond=0)
    return reset if reset > now else reset + timedelta(days=1)


def classify(output: str) -> str:
    """'budget' (wait for the reset), 'transient' (try again soon) or 'fatal'."""
    if "daily budget" in output:
        return "budget"
    if "stopped:" in output:
        return "transient"
    return "fatal"


def progress(output: str) -> int:
    return len(re.findall(r"INFO eval_rag: \S+ \d+/\d+", output))


def judged_by(split: str, name: str, judge: str | None = None) -> bool:
    """The result exists and, when `judge` is given, was judged by that model."""
    path = RESULTS / f"rag__{name}__{split}.json"
    if not path.is_file():
        return False
    return judge is None or json.loads(path.read_text(encoding="utf-8")).get("judge") == judge


def current_judge() -> tuple[str, str]:
    """(role, model) in use: one judge for every result, so a switch rejudges the earlier ones."""
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.is_file() else {}
    role = state.get("judge_role", "judge")
    return role, getattr(Settings(profile="local"), role).model


def done(split: str, configs: tuple[str, ...]) -> bool:
    model = current_judge()[1]
    return all(judged_by(split, name, model) for name in configs)


def say(message: str) -> None:
    line = f"{datetime.now(UTC):%Y-%m-%d %H:%M}Z {message}"
    if sys.stdout.isatty():  # detached, stdout already is the log file
        print(line, flush=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8", newline="\n") as out:
        out.write(line + "\n")


def save(**state: object) -> None:
    old = json.loads(STATE.read_text(encoding="utf-8")) if STATE.is_file() else {}
    new = {**old, **state, "updated": datetime.now(UTC).isoformat(timespec="seconds")}
    STATE.write_text(json.dumps(new, indent=2) + "\n", encoding="utf-8", newline="\n")


def run_eval(split: str, config: str, *flags: str) -> tuple[int, str]:
    env = {**os.environ, "LLM_MAX_RETRIES": "7", "PYTHONUTF8": "1"}
    command = [sys.executable, "-m", "pipelines.eval_rag", "--split", split, "--config", config]
    result = subprocess.run(
        [*command, *flags], capture_output=True, text=True, encoding="utf-8", env=env
    )
    return result.returncode, result.stdout + result.stderr


def sleep_until(moment: datetime) -> None:
    while (left := (moment - datetime.now(UTC)).total_seconds()) > 0:
        time.sleep(min(left, 300))


def wait(kind: str) -> None:
    if kind == "budget":
        moment = next_reset(datetime.now(UTC))
        say(f"daily budget spent, waiting for {moment:%H:%M}Z")
        sleep_until(moment)
    else:
        time.sleep(RETRY_S)


def stage(split: str, configs: tuple[str, ...]) -> None:
    """Generate every answer (no judge), then judge them; the judge changes only on a stall."""
    for name in configs:
        while not done(split, (name,)):
            state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.is_file() else {}
            role = current_judge()[0]
            code, output = run_eval(split, name, "--no-judge")
            if code == 0:
                code, output = run_eval(split, name, "--judge-role", role)
                generated = True
            else:
                generated = False
            say(f"{split}/{name} exit={code} judge={role if generated else '-'}: {output[-160:]!r}")
            if code == 0:
                break
            kind = classify(output)
            if kind == "fatal":
                raise SystemExit(f"stopped on an error that waiting will not fix:\n{output[-800:]}")
            if generated and kind == "transient":
                stalled = state.get("stalled_since")
                now = time.time()
                if state.get("stalled_progress") != progress(output):
                    save(stalled_since=now, stalled_progress=progress(output))
                elif stalled and now - stalled > JUDGE_PATIENCE_S and role == "judge":
                    say("the judge made no progress for hours: switching to judge_fallback")
                    save(judge_role="judge_fallback", stalled_since=None, stalled_progress=None)
                    continue
            wait(kind)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--detach", action="store_true", help="relaunch outside this terminal")
    parser.add_argument("--status", action="store_true")
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--"]:  # poe forwards the separator
        argv = argv[1:]
    args = parser.parse_args(argv)
    if args.status:
        print(STATE.read_text(encoding="utf-8") if STATE.is_file() else "{}")
        print("\n".join(LOG.read_text(encoding="utf-8").splitlines()[-8:]) if LOG.is_file() else "")
        return 0
    if args.detach:
        return detach()
    RUNS.mkdir(parents=True, exist_ok=True)
    if LOCK.is_file() and alive(int(LOCK.read_text(encoding="utf-8") or 0)):
        print("already running", file=sys.stderr)
        return 1
    LOCK.write_text(str(os.getpid()), encoding="utf-8")
    try:
        for split, configs in STAGES:
            if HOLD.is_file():
                say(f"HOLD present: stopping before {split}/{configs[0]}")
                return 0
            if not done(split, configs):
                say(f"stage {split}: {', '.join(configs)}")
                save(stage=f"{split}/{configs[0]}")
                stage(split, configs)
        save(stage="finished")
        say("every stage is finished")
    finally:
        LOCK.unlink(missing_ok=True)
    return 0


def alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
        ).stdout
        return f'"{pid}"' in out
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def detach() -> int:
    """Start this program again in its own process group, with no console, and return."""
    RUNS.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "pipelines.eval_all"]
    flags = 0
    if os.name == "nt":
        flags = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    with LOG.open("ab") as out:
        try:
            process = subprocess.Popen(
                command, stdout=out, stderr=out, stdin=subprocess.DEVNULL,
                creationflags=flags | (0x01000000 if os.name == "nt" else 0),  # BREAKAWAY_FROM_JOB
            )  # fmt: skip
        except OSError:  # the job does not allow breaking away
            process = subprocess.Popen(
                command, stdout=out, stderr=out, stdin=subprocess.DEVNULL, creationflags=flags
            )
    print(f"started pid {process.pid}; log {LOG}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

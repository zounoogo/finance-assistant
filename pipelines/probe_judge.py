"""Check a judge model on a few answers of `judge_labels.csv` and measure the judge prompt sizes.

Writes `eval/results/judge_probe.json`: sizes and JSON validity only, never a verdict.
"""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

from fa.evaluation.judge import JUDGE_PROMPT_VERSION, JUDGE_SYSTEM, build_judge_prompt, judge
from fa.llm import LLMError, build_backend, client_from_settings
from fa.settings import Settings

CSV_PATH = Path("eval/datasets/judge_labels.csv")
OUT_PATH = Path("eval/results/judge_probe.json")
N_JUDGED = 5


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--role", default="judge", choices=["judge", "judge_fallback"])
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--"]:  # poe forwards the separator
        argv = argv[1:]
    args = parser.parse_args(argv)
    settings = Settings(profile="local")
    with CSV_PATH.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter=";"))
    fields = ("question", "reference_answer", "system_answer")
    try:
        backend = build_backend(settings, args.role)
        sizes = [
            backend.count_tokens(f"{JUDGE_SYSTEM}\n{build_judge_prompt(*(r[f] for f in fields))}")
            for r in rows
        ]
        client = client_from_settings(settings, role=args.role)
        valid = []
        for row in rows[:N_JUDGED]:
            result = judge(client, *(row[f] for f in fields))
            valid.append(result.value is not None and result.completion.calls == 1)
    except LLMError as exc:
        print(exc, file=sys.stderr)
        return 1
    tpm = getattr(settings, args.role).tpm
    report = {
        "suite": "p2",
        "role": args.role,
        "model": backend.model,
        "prompt_version": JUDGE_PROMPT_VERSION,
        "prompts": len(sizes),
        "tokens_min": min(sizes),
        "tokens_median": statistics.median(sizes),
        "tokens_mean": round(statistics.mean(sizes), 1),
        "tokens_max": max(sizes),
        "calls_per_minute_under_tpm": None if tpm is None else int(tpm // statistics.mean(sizes)),
        "judged": len(valid),
        "valid_json_first_try": sum(valid),
    }
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())

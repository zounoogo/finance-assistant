"""Quality gate: compare the demo results of eval/results to eval/baseline.json.

uv run poe gate                    # fail on any metric below its baseline
uv run poe gate -- --write         # (re)build the baseline: measured values - 0.01
"""

import argparse
import json
import sys
from pathlib import Path

MARGIN = 0.01
CORPORA = ("fiqa", "sujet")
MODES = ("bm25", "dense", "hybrid")


def measured(results_dir: Path, corpus: str, mode: str) -> dict[str, float]:
    path = results_dir / f"demo__{corpus}__{mode}.json"
    return json.loads(path.read_text(encoding="utf-8"))["metrics"]


def build_baseline(results_dir: Path) -> dict:
    return {
        corpus: {
            mode: {k: v - MARGIN for k, v in measured(results_dir, corpus, mode).items()}
            for mode in MODES
        }
        for corpus in CORPORA
    }


def regressions(baseline: dict, results_dir: Path) -> list[str]:
    failures = []
    for corpus, modes in baseline.items():
        for mode, thresholds in modes.items():
            values = measured(results_dir, corpus, mode)
            for name, threshold in thresholds.items():
                if values.get(name, 0.0) < threshold:
                    failures.append(f"{corpus}/{mode} {name}: {values.get(name)} < {threshold:.4f}")
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", type=Path, default=Path("eval/baseline.json"))
    parser.add_argument("--results-dir", type=Path, default=Path("eval/results"))
    parser.add_argument("--write", action="store_true")
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--"]:  # poe forwards the separator
        argv = argv[1:]
    args = parser.parse_args(argv)

    if args.write:
        text = json.dumps(build_baseline(args.results_dir), indent=2) + "\n"
        args.baseline.write_text(text, encoding="utf-8", newline="\n")
        print(f"gate: wrote {args.baseline}")
        return 0
    if not args.baseline.is_file():
        print(f"gate: {args.baseline} not found yet, nothing to compare (skipped)")
        return 0
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    failures = regressions(baseline, args.results_dir)
    for failure in failures:
        print(f"gate: REGRESSION {failure}", file=sys.stderr)
    if not failures:
        print("gate: OK")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

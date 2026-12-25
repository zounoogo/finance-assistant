"""Quality gate: compare the demo results of eval/results to eval/baseline.json.

The `p2` section of the baseline lists result files: the served retrieval of each RAG corpus and,
with a wider margin, the figures of the deployed generation that need no judge agreement.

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
P2_RETRIEVAL = (  # the mode each corpus is served with (configs/profiles/demo.yaml)
    "p2__financebench__table__demo-dense__full__dev",
    "p2__qonto__-__demo-hybrid__-__dev",
    "p2__sujet__-__demo-bm25__-__val",
)
P2_GENERATION = "rag__demo__dev"
GENERATION_METRICS = ("correct_refusal_rate", "grounded_rate")
GENERATION_MARGIN = 0.10  # a handful of questions: one answer moves a rate by several points


def measured(results_dir: Path, corpus: str, mode: str) -> dict[str, float]:
    path = results_dir / f"demo__{corpus}__{mode}.json"
    return json.loads(path.read_text(encoding="utf-8"))["metrics"]


def p2_values(results_dir: Path, name: str) -> dict[str, float]:
    data = json.loads((results_dir / f"{name}.json").read_text(encoding="utf-8"))
    if "metrics" in data:
        return data["metrics"]
    return {k: data["overall"][k] for k in GENERATION_METRICS}


def p2_baseline(results_dir: Path) -> dict:
    """Thresholds of the result files that exist: nothing is invented for a run not made yet."""
    margins = {name: MARGIN for name in P2_RETRIEVAL} | {P2_GENERATION: GENERATION_MARGIN}
    return {
        name: {k: v - margin for k, v in p2_values(results_dir, name).items() if v is not None}
        for name, margin in margins.items()
        if (results_dir / f"{name}.json").is_file()
    }


def build_baseline(results_dir: Path) -> dict:
    baseline = {
        corpus: {
            mode: {k: v - MARGIN for k, v in measured(results_dir, corpus, mode).items()}
            for mode in MODES
        }
        for corpus in CORPORA
    }
    if p2 := p2_baseline(results_dir):
        baseline["p2"] = p2
    return baseline


def below(label: str, values: dict, thresholds: dict) -> list[str]:
    return [
        f"{label} {name}: {values.get(name)} < {threshold:.4f}"
        for name, threshold in thresholds.items()
        if (values.get(name) or 0.0) < threshold
    ]


def regressions(baseline: dict, results_dir: Path) -> list[str]:
    failures = []
    for corpus, modes in baseline.items():
        if corpus == "p2":
            for name, thresholds in modes.items():
                failures += below(name, p2_values(results_dir, name), thresholds)
            continue
        for mode, thresholds in modes.items():
            failures += below(f"{corpus}/{mode}", measured(results_dir, corpus, mode), thresholds)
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

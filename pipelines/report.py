"""Regenerate the README results table from eval/results/*.json.

uv run poe report
"""

import argparse
import sys
from pathlib import Path

from fa.evaluation.report import load_results, render_table, update_readme


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=Path("eval/results"))
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    args = parser.parse_args(argv)

    results = load_results(args.results_dir)
    readme = args.readme.read_text(encoding="utf-8")
    updated = update_readme(readme, render_table(results))
    args.readme.write_text(updated, encoding="utf-8", newline="\n")
    print(f"{args.readme}: {len(results)} result row(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Quality gate: compare the latest demo results to eval/baseline.json (step 1.11).

Until the baseline exists (before step 1.11), there is nothing to compare: the gate passes
and says so, so that CI can call it from day one.
"""

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", type=Path, default=Path("eval/baseline.json"))
    parser.add_argument("--results-dir", type=Path, default=Path("eval/results"))
    args = parser.parse_args(argv)

    if not args.baseline.is_file():
        print(f"gate: {args.baseline} not found yet, nothing to compare (skipped)")
        return 0
    print("gate: baseline found but the comparison is not implemented yet (step 1.11)")
    return 1


if __name__ == "__main__":
    sys.exit(main())

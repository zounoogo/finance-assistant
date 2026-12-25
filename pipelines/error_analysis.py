"""Classify the wrong and refused answers of one config (step 2.10).

    uv run poe error-analysis -- --config best --split test

Reads the answers written by `eval-rag` (and those of `oracle`), writes
`eval/results/errors_<config>.csv` with an empty `category_manual` column, and the distribution in
`eval/results/errors_<config>.json`. A filled `category_manual` wins when the script is run again.
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from fa.evaluation.errors import categorise, distribution, is_failure
from fa.settings import Settings
from pipelines.rag_eval import CONFIG_NAMES, load_cases

RESULTS_DIR = Path("eval/results")
COLUMNS = [
    "case_id",
    "corpus",
    "kind",
    "question",
    "reference",
    "answer",
    "category_auto",
    "category_manual",
]


def read_parquet(path: Path) -> Any:
    """Read a Parquet file. pandas is in group `ml`: imported on demand (the CI lacks it)."""
    import pandas as pd

    return pd.read_parquet(path)


def read_rows(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def manual_labels(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {
            row["case_id"]: row["category_manual"].strip()
            for row in csv.DictReader(handle)
            if row["category_manual"].strip()
        }


def classify(
    rows: list[dict], oracle: list[dict], cases: dict, reasoning: dict, manual: dict
) -> list[dict]:
    oracle_ok = {row["case_id"] for row in oracle if row["verdict"] == "correct"}
    failures = []
    for row in rows:
        if not is_failure(row):
            continue
        case = cases[row["case_id"]]
        in_context = row["page_hit"]
        if in_context is None and case.gold_ids:
            in_context = bool(set(case.gold_ids) & set(row["passages"]))
        category = categorise(
            row, in_context, reasoning.get(row["case_id"]), row["case_id"] in oracle_ok
        )
        failures.append(
            {
                **{key: row[key] for key in COLUMNS[:6]},
                "category_auto": category,
                "category_manual": manual.get(row["case_id"], ""),
            }
        )
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="best", choices=CONFIG_NAMES)
    parser.add_argument("--split", default="test", choices=["dev", "test"])
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--"]:  # poe forwards the separator
        argv = argv[1:]
    args = parser.parse_args(argv)
    settings = Settings(profile="local")
    runs = settings.data_dir / "rag_runs"
    paths = [runs / f"{name}__{args.split}.jsonl" for name in (args.config, "oracle")]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        print(f"run eval-rag first, missing: {missing}", file=sys.stderr)
        return 1
    questions = read_parquet(settings.data_dir / "processed/financebench/questions.parquet")
    reasoning = questions.set_index("financebench_id")["question_reasoning"].dropna().to_dict()
    cases = {case.case_id: case for case in load_cases(settings.data_dir, args.split)}
    stem = f"errors_{args.config}" + ("" if args.split == "test" else f"_{args.split}")
    out = RESULTS_DIR / f"{stem}.csv"
    failures = classify(
        read_rows(paths[0]), read_rows(paths[1]), cases, reasoning, manual_labels(out)
    )
    with out.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, COLUMNS)
        writer.writeheader()
        writer.writerows(failures)
    summary = {
        "suite": "p2",
        "kind": "errors",
        "config": args.config,
        "split": args.split,
        "failures": len(failures),
        "verified_by_hand": sum(bool(f["category_manual"]) for f in failures),
        "categories": distribution([f["category_manual"] or f["category_auto"] for f in failures]),
    }
    text = json.dumps(summary, indent=2) + "\n"
    (RESULTS_DIR / f"{stem}.json").write_text(text, encoding="utf-8", newline="\n")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Compare the LLM judge with the hand labels of `judge_labels.csv` (step 2.8).

Writes `eval/results/judge_calibration__<prompt version>.json` (figures only) and the disagreements,
with their texts, to `data/judge/`. The threshold applies to the rows labelled by hand, i.e. not to
the refusals that came pre-labelled (decision 0013). Verdicts are cached: a rerun resumes.
"""

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

from fa.evaluation.judge import JUDGE_PROMPT_VERSION, VERDICTS, agreement, grade
from fa.llm import LLMError, client_from_settings
from fa.settings import Settings

CSV_PATH = Path("eval/datasets/judge_labels.csv")
KEY_PATH = Path("eval/datasets/judge_labels_key.json")
RESULTS_DIR = Path("eval/results")
THRESHOLD = 0.85
TEXT_FIELDS = ("question", "reference_answer", "system_answer")

log = logging.getLogger("judge_calibrate")


def read_labels(path: Path = CSV_PATH) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter=";"))
    for row in rows:
        row["human_label"] = (row.get("human_label") or "").strip().lower()
    wrong = [row["id"] for row in rows if row["human_label"] not in VERDICTS]
    if wrong:
        raise ValueError(f"{path}: human_label must be one of {VERDICTS}, check ids {wrong}")
    return rows


def report(rows: list[dict], prefilled: set[int], model: str) -> dict:
    pairs = [(row["human_label"], row["judge_verdict"]) for row in rows]
    hand = [p for p, row in zip(pairs, rows, strict=True) if int(row["id"]) not in prefilled]
    hand_labelled = agreement(hand)
    return {
        "suite": "p2",
        "model": model,
        "prompt_version": JUDGE_PROMPT_VERSION,
        "threshold": THRESHOLD,
        "passed": hand_labelled["agreement"] >= THRESHOLD,
        "hand_labelled": hand_labelled,
        "all_rows": agreement(pairs),
    }


def write_disagreements(rows: list[dict], path: Path) -> int:
    wrong = [row for row in rows if row["human_label"] != row["judge_verdict"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["id", *TEXT_FIELDS, "human_label", "judge_verdict", "judge_reason"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, columns, delimiter=";", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(wrong)
    return len(wrong)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--role", default="judge", choices=["judge", "judge_fallback"])
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--"]:  # poe forwards the separator
        argv = argv[1:]
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("google_genai").setLevel(logging.WARNING)

    settings = Settings(profile="local")
    keys = json.loads(KEY_PATH.read_text(encoding="utf-8"))
    prefilled = {key["id"] for key in keys if key["refused"]}
    try:
        rows = read_labels()
        client = client_from_settings(settings, role=args.role)
        for number, row in enumerate(rows, 1):
            texts = (row[field] for field in TEXT_FIELDS)
            graded = grade(client, *texts, refused=int(row["id"]) in prefilled)
            row["judge_verdict"], row["judge_reason"], _ = graded
            log.info("%d/%d judged", number, len(rows))
    except (LLMError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    summary = report(rows, prefilled, getattr(settings, args.role).model)
    suffix = "" if args.role == "judge" else "__fallback"  # one file per judge model
    out = RESULTS_DIR / f"judge_calibration__{JUDGE_PROMPT_VERSION}{suffix}.json"
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    disagreements = (
        settings.data_dir / "judge" / f"disagreements__{JUDGE_PROMPT_VERSION}{suffix}.csv"
    )
    count = write_disagreements(rows, disagreements)
    print(json.dumps(summary))
    log.info("%d disagreements in %s", count, disagreements)
    return 0


if __name__ == "__main__":
    sys.exit(main())

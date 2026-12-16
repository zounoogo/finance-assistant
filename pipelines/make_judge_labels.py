"""Write `eval/datasets/judge_labels.csv`: 30 dev answers to label by hand (calibration, step 2.8).

The CSV holds no verdict and no config name; which config wrote which answer is in the key file.
"""

import argparse
import csv
import json
import logging
import random
import sys
from pathlib import Path

from fa.llm import LLMError, client_from_settings
from fa.rag.schemas import RagResult
from fa.settings import Settings
from pipelines.rag_eval import CONFIG_NAMES, Case, Runner, load_cases, load_config

CSV_PATH = Path("eval/datasets/judge_labels.csv")
KEY_PATH = Path("eval/datasets/judge_labels_key.json")
COLUMNS = ["id", "question", "reference_answer", "system_answer", "human_label"]
# Cases per config: (financebench, qonto, unanswerable). closed_book and oracle get answerable
# questions only: without documents, or with the evidence, "unanswerable" means nothing.
MIX = {
    "closed_book": (3, 2, 0),
    "dense": (2, 1, 2),
    "hybrid": (2, 1, 2),
    "hybrid_rerank": (2, 1, 2),
    "best": (2, 1, 2),
    "oracle": (3, 2, 0),
}
UNANSWERABLE_KINDS = (
    "removed_document",
    "off_topic",
    "absent_company",
    "removed_document",
    "off_topic",
    "absent_company",
    "removed_document",
    "off_topic",
)
SEED = 42

log = logging.getLogger("make_judge_labels")


def sample(cases: list[Case], seed: int = SEED) -> list[tuple[str, Case]]:
    """(config, case) pairs, no question twice."""
    rng = random.Random(seed)
    pools: dict[str, list[Case]] = {}
    for case in cases:
        key = case.corpus if case.kind == "answerable" else case.kind
        pools.setdefault(key, []).append(case)
    for pool in pools.values():
        rng.shuffle(pool)
    kinds = iter(UNANSWERABLE_KINDS)
    picked = []
    for name in CONFIG_NAMES:
        financebench, qonto, unanswerable = MIX[name]
        chosen = [pools["financebench"].pop() for _ in range(financebench)]
        chosen += [pools["qonto"].pop() for _ in range(qonto)]
        chosen += [pools[next(kinds)].pop() for _ in range(unanswerable)]
        picked += [(name, case) for case in chosen]
    return picked


def shown_answer(result: RagResult) -> str:
    """What the system did, as both the human and the judge see it."""
    if result.parse_error:
        return "[RÉPONSE ILLISIBLE]"
    if result.refused:
        return f"[REFUS] {result.answer}".strip()
    return result.answer


def write_files(rows: list[dict], keys: list[dict], seed: int = SEED) -> None:
    """Shuffled, so that the order says nothing about the config."""
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    # utf-8 with BOM and ";": opens with the accents and the columns in a French Excel
    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, COLUMNS, delimiter=";")
        writer.writeheader()
        for number, index in enumerate(order, 1):
            writer.writerow({"id": number, **rows[index], "human_label": ""})
    numbered = [{"id": number, **keys[index]} for number, index in enumerate(order, 1)]
    KEY_PATH.write_text(
        json.dumps(numbered, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, help="chain check: first N answers, no file written")
    parser.add_argument("--force", action="store_true", help="overwrite a labelled CSV")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for name in ("httpx", "sentence_transformers", "google_genai"):
        logging.getLogger(name).setLevel(logging.WARNING)

    if CSV_PATH.exists() and not args.force and args.limit is None:
        print(f"{CSV_PATH} exists (it may hold your labels): use --force", file=sys.stderr)
        return 1
    settings = Settings(profile="local")
    picked = sample(load_cases(settings.data_dir))[: args.limit]
    rows, keys = [], []
    try:
        runner = Runner(settings, client_from_settings(settings))
        for number, (name, case) in enumerate(picked, 1):
            result = runner.run(load_config(name), case)
            log.info(
                "%d/%d %s %s %s cached=%s tokens=%s",
                number,
                len(picked),
                name,
                case.corpus,
                case.kind,
                result.cached,
                result.input_tokens,
            )
            rows.append(
                {
                    "question": case.question,
                    "reference_answer": case.reference,
                    "system_answer": shown_answer(result),
                }
            )
            keys.append(
                {
                    "config": name,
                    "case_id": case.case_id,
                    "corpus": case.corpus,
                    "kind": case.kind,
                    "refused": result.refused,
                    "parse_error": result.parse_error,
                    "grounded": None if name == "closed_book" else result.grounded,
                    "invalid_citations": result.invalid_citations,
                }
            )
    except LLMError as exc:  # answers already paid are cached: the same command resumes
        print(f"stopped after {len(rows)} answers: {exc}", file=sys.stderr)
        return 1
    if args.limit is None:
        write_files(rows, keys)
        log.info("%s: %d answers to label", CSV_PATH, len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())

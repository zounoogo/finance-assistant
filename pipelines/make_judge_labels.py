"""Write `eval/datasets/judge_labels.csv`: 45 dev answers to label by hand (calibration, step 2.8).

30 answers spread over the configs, plus 15 that are not refusals. The CSV holds no verdict and no
config name; which config wrote which answer is in the key file. Refusals come pre-labelled
`refused` (a rule, not a judgement): only the other answers need a human.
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
EXTRA_ANSWERS = 15  # non-refused: the rows where right and wrong can differ

log = logging.getLogger("make_judge_labels")


def sample(cases: list[Case], seed: int = SEED) -> list[tuple[str, Case]]:
    """(config, case) pairs, no case twice."""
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


def extra_candidates(
    cases: list[Case], picked: list[tuple[str, Case]], seed: int = SEED
) -> list[tuple[str, Case]]:
    """Unused answerable questions; each config in turn gets one of each corpus."""
    rng = random.Random(seed)
    used = {case.question for _, case in picked}
    pools = []
    for corpus in ("financebench", "qonto"):
        pool = [c for c in cases if c.kind == "answerable" and c.corpus == corpus]
        pool = [c for c in pool if c.question not in used]
        rng.shuffle(pool)
        pools.append(pool)
    ordered = [case for pair in zip(*pools, strict=False) for case in pair]
    return [(CONFIG_NAMES[(i // 2) % len(CONFIG_NAMES)], case) for i, case in enumerate(ordered)]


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
            label = "refused" if keys[index].get("refused") else ""
            writer.writerow({"id": number, **rows[index], "human_label": label})
    numbered = [{"id": number, **keys[index]} for number, index in enumerate(order, 1)]
    KEY_PATH.write_text(
        json.dumps(numbered, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )


def answer(runner: Runner, name: str, case: Case) -> tuple[dict, dict]:
    """One CSV row and its key entry."""
    result = runner.run(load_config(name), case)
    log.info(
        "%s %s %s cached=%s tokens=%s refused=%s",
        name,
        case.corpus,
        case.kind,
        result.cached,
        result.input_tokens,
        result.refused,
    )
    row = {
        "question": case.question,
        "reference_answer": case.reference,
        "system_answer": shown_answer(result),
    }
    key = {
        "config": name,
        "case_id": case.case_id,
        "corpus": case.corpus,
        "kind": case.kind,
        "refused": result.refused,
        "parse_error": result.parse_error,
        "grounded": None if name == "closed_book" else result.grounded,
        "invalid_citations": result.invalid_citations,
    }
    return row, key


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, help="chain check: first N answers, no file written")
    parser.add_argument("--force", action="store_true", help="overwrite a labelled CSV")
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--"]:  # poe forwards the separator
        argv = argv[1:]
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for name in ("httpx", "sentence_transformers", "google_genai"):
        logging.getLogger(name).setLevel(logging.WARNING)

    if CSV_PATH.exists() and not args.force and args.limit is None:
        print(f"{CSV_PATH} exists (it may hold your labels): use --force", file=sys.stderr)
        return 1
    settings = Settings(profile="local")
    cases = load_cases(settings.data_dir)
    base = sample(cases)
    rows, keys = [], []
    try:
        runner = Runner(settings, client_from_settings(settings))
        for name, case in base[: args.limit]:
            row, key = answer(runner, name, case)
            rows.append(row)
            keys.append(key)
        wanted = EXTRA_ANSWERS if args.limit is None else 0
        for name, case in extra_candidates(cases, base):
            if not wanted:
                break
            row, key = answer(runner, name, case)
            if not (key["refused"] or key["parse_error"]):
                rows.append(row)
                keys.append(key)
                wanted -= 1
    except LLMError as exc:  # answers already paid are cached: the same command resumes
        print(f"stopped after {len(rows)} answers: {exc}", file=sys.stderr)
        return 1
    if args.limit is None:
        write_files(rows, keys)
        log.info("%s: %d answers to label", CSV_PATH, len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())

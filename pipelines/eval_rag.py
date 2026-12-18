"""Evaluate one or all RAG configs on a split (step 2.9): answer, judge, summarise.

Writes `eval/results/rag__<config>__<split>.json` (figures only) and one line per answer, with its
texts, to `data/rag_runs/`. Every LLM call is cached: after a quota stop, the same command resumes.
"""

import argparse
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

from fa.evaluation.judge import JUDGE_PROMPT_VERSION, grade
from fa.evaluation.rag_scores import summarize
from fa.evaluation.runner import _git
from fa.evaluation.tracking import log_run
from fa.llm import LLMClient, LLMError, client_from_settings
from fa.rag.schemas import RagResult
from fa.settings import Settings
from pipelines.make_judge_labels import shown_answer
from pipelines.rag_eval import (
    CONFIG_NAMES,
    Case,
    RagConfig,
    Runner,
    load_cases,
    load_config,
    sujet_cases,
)

RESULTS_DIR = Path("eval/results")

log = logging.getLogger("eval_rag")


def cases_for(config: RagConfig, data_dir: Path, split: str) -> list[Case]:
    """Without documents, or with the evidence, only answerable and judged questions mean
    anything."""
    if config.retrieval == "search":
        return load_cases(data_dir, split) + sujet_cases(data_dir, split)
    return [case for case in load_cases(data_dir, split) if case.kind == "answerable"]


def estimate(cases: list[Case]) -> dict[str, int]:
    """Upper bound of the calls: flagged refusals are not judged."""
    return {"generation": len(cases), "judge": sum(case.corpus != "sujet" for case in cases)}


def page_hit(case: Case, result: RagResult) -> bool | None:
    if not case.evidence:
        return None
    shown = {(p.doc, p.page - 1) for p in result.passages if p.page is not None}
    return bool(shown & set(case.evidence))


def gold_url_cited(case: Case, result: RagResult) -> bool | None:
    if not case.gold_ids:
        return None
    gold = {p.url for p in result.passages if p.doc_id in case.gold_ids}
    return any(citation.url in gold for citation in result.citations)


def answer_row(
    runner: Runner, judge_client: LLMClient, config: RagConfig, case: Case
) -> tuple[dict, int]:
    """The row of one question and the number of judge calls it took."""
    result = runner.run(config, case)
    verdict, reason, judge_calls = None, None, 0
    if case.corpus != "sujet" and not result.parse_error:
        verdict, reason, judge_calls = grade(
            judge_client, case.question, case.reference, shown_answer(result), result.refused
        )
    row = {
        "case_id": case.case_id,
        "corpus": case.corpus,
        "kind": case.kind,
        "question": case.question,
        "reference": case.reference,
        "answer": shown_answer(result),
        "refused": result.refused,
        "verdict": verdict,
        "judge_reason": reason,
        "grounded": None if config.retrieval == "none" else result.grounded,
        "page_hit": None if config.retrieval == "none" else page_hit(case, result),
        "gold_url_cited": None if config.retrieval == "none" else gold_url_cited(case, result),
        "parse_error": result.parse_error,
        "invalid_citations": result.invalid_citations,
        "passages": [p.doc_id for p in result.passages],
        "latency_ms": result.latency_ms.get("total"),
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "llm_calls": result.llm_calls,
    }
    return row, judge_calls


def report(config: str, split: str, rows: list[dict], models: dict, judge_calls: int) -> dict:
    corpora = sorted({row["corpus"] for row in rows})
    return {
        "suite": "p2",
        "kind": "rag",
        "config": config,
        "split": split,
        **models,
        "judge_prompt_version": JUDGE_PROMPT_VERSION,
        "git_sha": _git("rev-parse", "HEAD") or "unknown",
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "calls": {"generation": sum(r["llm_calls"] for r in rows), "judge": judge_calls},
        "overall": summarize(rows),
        "by_corpus": {c: summarize([r for r in rows if r["corpus"] == c]) for c in corpora},
    }


def _write(summary: dict, rows: list[dict], data_dir: Path) -> None:
    stem = f"{summary['config']}__{summary['split']}"
    out = RESULTS_DIR / f"rag__{stem}.json"
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    runs = data_dir / "rag_runs" / f"{stem}.jsonl"
    runs.parent.mkdir(parents=True, exist_ok=True)
    lines = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    runs.write_text(lines, encoding="utf-8", newline="\n")
    log_run(
        f"rag__{stem}",
        params={k: summary[k] for k in ("config", "split", "generator", "judge")},
        metrics=summary["overall"],
        results=summary,
        experiment="p2-rag",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="all", choices=["all", *CONFIG_NAMES, "demo"])
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--limit", type=int, help="chain check: first N questions, no file")
    parser.add_argument("--estimate", action="store_true", help="print the calls and stop")
    parser.add_argument(
        "--judge-role",
        default="judge",
        choices=["judge", "judge_fallback"],
        help="the calibrated fallback model, when the first judge stays unavailable",
    )
    parser.add_argument(
        "--no-judge", action="store_true", help="only generate, to fill the cache; no file"
    )
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--"]:  # poe forwards the separator
        argv = argv[1:]
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for name in ("httpx", "httpx2", "sentence_transformers", "google_genai"):
        logging.getLogger(name).setLevel(logging.WARNING)

    settings = Settings(profile="local")
    names = CONFIG_NAMES if args.config == "all" else (args.config,)
    plan = {name: load_config(name) for name in names}
    cases = {n: cases_for(c, settings.data_dir, args.split)[: args.limit] for n, c in plan.items()}
    totals = {
        role: sum(estimate(c)[role] for c in cases.values()) for role in ("generation", "judge")
    }
    print(f"split {args.split}, at most {totals} calls before the cache")
    if args.estimate:
        return 0
    try:
        generator = client_from_settings(settings)
        judge_client = client_from_settings(settings, role=args.judge_role)
        runners = {"local": Runner(settings, generator)}
        judge_model = getattr(settings, args.judge_role).model
        models = {"generator": settings.llm.model, "judge": judge_model}
        for name, config in plan.items():
            if config.profile not in runners:  # the judge and generator stay the local ones
                runners[config.profile] = Runner(Settings(profile=config.profile), generator)
            runner = runners[config.profile]
            rows, judge_calls = [], 0
            for number, case in enumerate(cases[name], 1):
                if args.no_judge:
                    runner.run(config, case)
                else:
                    row, calls = answer_row(runner, judge_client, config, case)
                    rows.append(row)
                    judge_calls += calls
                log.info("%s %d/%d", name, number, len(cases[name]))
            if args.limit is None and not args.no_judge:
                _write(report(name, args.split, rows, models, judge_calls), rows, settings.data_dir)
    except LLMError as exc:  # paid answers are cached: the same command resumes
        print(f"stopped: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

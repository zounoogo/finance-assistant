"""Generation metrics of step 2.9, from one row per answered question.

A row holds: kind, corpus, refused (pipeline flag), verdict (judge, None if not judged), grounded
(None without passages), page_hit, gold_url_cited (None where it does not apply), parse_error,
latency_ms, input_tokens, output_tokens.
"""

from collections.abc import Sequence

import numpy as np


def refused(row: dict) -> bool:
    """Flagged by the pipeline, or read as a refusal by the judge."""
    return bool(row["refused"]) or row["verdict"] == "refused"


def _rate(flags: Sequence[bool]) -> float | None:
    return round(sum(flags) / len(flags), 4) if flags else None


def _mean(values: list) -> float | None:
    return round(float(np.mean(values)), 1) if values else None


def _present(rows: list[dict], field: str) -> list:
    return [row[field] for row in rows if row[field] is not None]


def summarize(rows: list[dict]) -> dict:
    """Rates are None when no row is concerned."""
    answerable = [row for row in rows if row["kind"] == "answerable"]
    unanswerable = [row for row in rows if row["kind"] != "answerable"]
    judged = [row for row in answerable if row["verdict"] is not None or row["refused"]]
    answered = [row for row in rows if not refused(row)]
    latency = _present(rows, "latency_ms")
    return {
        "n": len(rows),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "n_judged": len(judged),
        "accuracy": _rate([not refused(r) and r["verdict"] == "correct" for r in judged]),
        "refusal_rate": _rate([refused(r) for r in rows]),
        "correct_refusal_rate": _rate([refused(r) for r in unanswerable]),
        "unjustified_refusal_rate": _rate([refused(r) for r in answerable]),
        "grounded_rate": _rate(_present(answered, "grounded")),
        "page_hit": _rate(_present(answerable, "page_hit")),
        "gold_url_cited_rate": _rate(_present(answered, "gold_url_cited")),
        "parse_errors": sum(bool(r["parse_error"]) for r in rows),
        "latency_p50_ms": None if not latency else round(float(np.percentile(latency, 50)), 1),
        "latency_p95_ms": None if not latency else round(float(np.percentile(latency, 95)), 1),
        "input_tokens_mean": _mean(_present(rows, "input_tokens")),
        "output_tokens_mean": _mean(_present(rows, "output_tokens")),
    }

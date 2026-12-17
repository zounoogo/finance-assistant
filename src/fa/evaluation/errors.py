"""Rules that propose a category for each wrong or refused answer (step 2.10).

The proposal is a starting point: `category_manual` is filled by hand on a sample.
"""

from collections import Counter

RETRIEVAL_MISS = "retrieval_miss"  # the evidence was not in the context
MISREAD = "misread"  # the right page was there, the answer is wrong
CALCULATION = "calculation"  # the data was there, the question needs a computation
UNJUSTIFIED_REFUSAL = "unjustified_refusal"
OTHER = "other"  # other, or a debatable reference
CATEGORIES = (RETRIEVAL_MISS, MISREAD, CALCULATION, UNJUSTIFIED_REFUSAL, OTHER)


def is_failure(row: dict) -> bool:
    """An answerable question not answered correctly, or an unanswerable one that was answered."""
    refused = row["refused"] or row["verdict"] == "refused"
    if row["kind"] != "answerable":
        return not refused
    if row["corpus"] == "sujet":  # no reference answer: not judged
        return False
    return refused or row["verdict"] != "correct"


def categorise(row: dict, in_context: bool | None, reasoning: str | None, oracle_ok: bool) -> str:
    """`in_context`: the evidence was given to the model. `oracle_ok`: with the evidence alone,
    the answer was right."""
    if row["kind"] != "answerable":
        return OTHER
    if in_context is False:
        return RETRIEVAL_MISS
    if row["refused"] or row["verdict"] == "refused":
        return UNJUSTIFIED_REFUSAL
    if reasoning and "numerical" in reasoning.lower():
        return CALCULATION
    if in_context and (oracle_ok or not row["grounded"]):
        return MISREAD
    return OTHER


def distribution(categories: list[str]) -> dict[str, dict[str, float]]:
    counts = Counter(categories)
    total = len(categories)
    return {
        name: {"count": counts[name], "share": round(counts[name] / total, 4) if total else 0.0}
        for name in CATEGORIES
    }

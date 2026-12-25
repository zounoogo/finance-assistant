"""FinanceBench (PatronusAI/financebench): 150 annotated questions over 84 SEC filings.

Pure Python (no pyarrow): rows come from the Hub JSONL file, tables are lists of dicts.
"""

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from typing import Any

from fa.data.splits import split_financebench

FIELDS = (
    "financebench_id",
    "company",
    "doc_name",
    "doc_link",
    "doc_type",
    "doc_period",
    "question",
    "answer",
    "justification",
    "question_type",
    "question_reasoning",
)
EVIDENCE_FIELDS = ("doc_name", "evidence_page_num", "evidence_text", "evidence_text_full_page")


def parse_jsonl(text: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def build_questions(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One record per question, with its split and its evidence as a JSON string.

    Evidence items keep their real fields: `evidence_page_num` is stored as given by the dataset,
    its 0/1 convention is settled on the PDFs in step 2.3.
    """
    rows = list(rows)
    splits = split_financebench(r["financebench_id"] for r in rows)
    assert len(splits) == len(rows), "financebench_id values are not unique"
    questions = []
    for row in rows:
        evidence = [{field: item[field] for field in EVIDENCE_FIELDS} for item in row["evidence"]]
        assert evidence, f"{row['financebench_id']}: no evidence"
        for item in evidence:
            assert isinstance(item["evidence_page_num"], int) and item["evidence_page_num"] >= 0
            assert item["doc_name"] == row["doc_name"], f"{row['financebench_id']}: evidence doc"
        record = {field: row.get(field) for field in FIELDS}
        record["doc_period"] = int(row["doc_period"])
        record["split"] = splits[row["financebench_id"]]
        record["evidence"] = json.dumps(evidence, ensure_ascii=False)
        questions.append(record)
    return questions


def build_documents(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One record per PDF (`doc_name`), sorted by name; a name must map to a single link."""
    docs: dict[str, dict[str, Any]] = {}
    for row in rows:
        doc = {k: row[k] for k in ("doc_name", "company", "doc_link", "doc_type", "doc_period")}
        previous = docs.setdefault(doc["doc_name"], doc)
        assert previous == doc, f"{doc['doc_name']}: inconsistent document metadata"
    return [docs[name] for name in sorted(docs)]


_PERIOD = re.compile(r"(?:19|20)\d{2}|\bFY\s?\d{2}\b|\bQ[1-4]\b", re.IGNORECASE)


def mentions_period(question: str) -> bool:
    """True if the question names a year, a fiscal year (FY22) or a quarter (Q2)."""
    return _PERIOD.search(question) is not None


_FALLBACK = re.compile(r"\bif\b[^.?]*\b(?:then\s+)?state\b", re.IGNORECASE)


def has_fallback_instruction(question: str) -> bool:
    """True if the question says what to answer when the information is missing ("... state 0")."""
    return _FALLBACK.search(question) is not None


def select_removed_document_questions(
    questions: Iterable[Mapping[str, Any]], documents: Iterable[Mapping[str, Any]], n: int
) -> list[Mapping[str, Any]]:
    """Dev questions whose answer cannot be found in another document once theirs is removed.

    A question qualifies if its document is the only latest one of its company (no other document
    of the company has the same or a later `doc_period`): later filings repeat prior-year figures,
    and duplicate filings would still contain the answer. The question must also name its period,
    otherwise another filing could answer it, and must not say what to answer when the information
    is missing (a refusal would not be the only valid answer). Documents are distinct; ties are
    broken by the hash order of the id, so the choice does not depend on how the questions read.
    """
    docs = list(documents)
    latest: dict[str, str] = {}
    for company in {d["company"] for d in docs}:
        theirs = [d for d in docs if d["company"] == company]
        top = max(d["doc_period"] for d in theirs)
        at_top = [d["doc_name"] for d in theirs if d["doc_period"] == top]
        if len(at_top) == 1:
            latest[company] = at_top[0]
    candidates = [
        q
        for q in questions
        if q["split"] == "dev"
        and latest.get(q["company"]) == q["doc_name"]
        and mentions_period(q["question"])
        and not has_fallback_instruction(q["question"])
    ]
    candidates.sort(key=lambda q: hashlib.sha1(q["financebench_id"].encode()).hexdigest())
    chosen: list[Mapping[str, Any]] = []
    for question in candidates:
        if all(question["doc_name"] != c["doc_name"] for c in chosen):
            chosen.append(question)
    return chosen[:n]

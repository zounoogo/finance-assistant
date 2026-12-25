"""Settle the 0/1 page convention of FinanceBench `evidence_page_num` on the real PDF text.

    uv run python pipelines/check_page_convention.py

For each evidence item of the 50 dev questions, the evidence text is searched in the PDF page at
index `evidence_page_num + offset` for offset -1, 0 and +1 (0 means the number is the 0-based PDF
index). Two criteria are counted (`fa.rag.pages`): the share of words found (first criterion) and
the share of character 8-grams found (kept). Output: eval/results/page_convention.json.
Needs `uv run poe ingest-pdfs` first. Dev questions only.
"""

import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

from fa.rag.pages import MATCH_THRESHOLD, evidence_match, similarity, word_match

OFFSETS = (-1, 0, 1)


def main() -> int:
    folder = Path("data/processed/financebench")
    pages = {
        (r["doc_name"], r["page_index"]): r["text"]
        for r in pq.read_table(folder / "pages.parquet").to_pylist()
    }
    questions = [
        q for q in pq.read_table(folder / "questions.parquet").to_pylist() if q["split"] == "dev"
    ]
    items = [(q["financebench_id"], e) for q in questions for e in json.loads(q["evidence"])]
    result: dict = {
        "split": "dev",
        "questions": len(questions),
        "evidence_items": len(items),
        "threshold": MATCH_THRESHOLD,
        "offsets": {},
        "word_criterion_below_threshold_at_offset_0": [],
    }
    for offset in OFFSETS:
        counts = {"word_match": 0, "gram_match": 0, "missing_page": 0}
        full_page = []
        for _, e in items:
            text = pages.get((e["doc_name"], e["evidence_page_num"] + offset))
            if text is None:
                counts["missing_page"] += 1
                continue
            counts["word_match"] += word_match(e["evidence_text"], text) >= MATCH_THRESHOLD
            counts["gram_match"] += evidence_match(e["evidence_text"], text) >= MATCH_THRESHOLD
            full_page.append(similarity(e["evidence_text_full_page"], text))
        counts["mean_full_page_similarity"] = sum(full_page) / len(full_page) if full_page else 0.0
        result["offsets"][str(offset)] = counts
    for qid, e in items:
        text = pages[(e["doc_name"], e["evidence_page_num"])]
        if word_match(e["evidence_text"], text) < MATCH_THRESHOLD:
            result["word_criterion_below_threshold_at_offset_0"].append(
                {
                    "financebench_id": qid,
                    "doc_name": e["doc_name"],
                    "page": e["evidence_page_num"],
                    "word_match": round(word_match(e["evidence_text"], text), 3),
                    "gram_match": round(evidence_match(e["evidence_text"], text), 3),
                }
            )
    out = Path("eval/results/page_convention.json")
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result["offsets"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

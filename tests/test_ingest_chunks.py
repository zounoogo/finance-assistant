import json

import pytest

pytest.importorskip("pyarrow")  # group ml; skipped in CI

from pipelines.ingest_pdfs import build_chunks  # noqa: E402


def count(text: str) -> int:
    return len(text.split())


def _page(doc: str, index: int, text: str, tables=None) -> dict:
    return {
        "doc_name": doc,
        "page_index": index,
        "printed_page": str(index + 1),
        "text": text,
        "body": text,
        "title": "Statement of cash flows",
        "tables": json.dumps(tables or []),
    }


DOCS = {
    "ACME_2022_10K": {"doc_name": "ACME_2022_10K", "company": "ACME", "doc_link": "https://x/a.pdf"}
}


def test_chunks_carry_header_page_and_metadata() -> None:
    pages = [_page("ACME_2022_10K", 0, "alpha " * 30), _page("ACME_2022_10K", 1, "beta " * 30)]
    chunks = build_chunks(pages, DOCS, "plain", count)
    assert [c["page"] for c in chunks] == [0, 1]  # 0-based, same convention as evidence_page_num
    assert chunks[1]["text"].startswith("[ACME | ACME_2022_10K | p.1]")
    assert all(c["company"] == "ACME" and c["url"] == "https://x/a.pdf" for c in chunks)
    assert chunks[0]["printed_page"] == "1"


def test_table_variant_adds_table_chunks_and_identical_pages_are_deduplicated() -> None:
    table = [["(Millions)", "2018", "2017"], ["Net income", "$5,363", "4,869"]]
    pages = [_page("ACME_2022_10K", 3, "intro text " * 10, [table])]
    chunks = build_chunks(pages, DOCS, "table", count)
    assert [c["kind"] for c in chunks] == ["text", "table"]
    assert "| Net income | $5,363 | 4,869 |" in chunks[1]["text"]
    assert "Statement of cash flows" in chunks[1]["text"]
    twice = build_chunks([pages[0], pages[0]], DOCS, "table", count)
    assert len(twice) == len(chunks)  # the same text is kept once
    assert len({c["doc_id"] for c in chunks}) == len(chunks)

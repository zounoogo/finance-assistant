import json
from pathlib import Path

import pytest

from fa.rag.pages import (
    EVIDENCE_PAGE_BASE,
    MATCH_THRESHOLD,
    compact,
    detect_printed_page,
    display_page,
    evidence_match,
    evidence_page_index,
    similarity,
    words,
)

ROOT = Path(__file__).resolve().parents[1]


def test_convention_is_zero_based_pdf_index() -> None:
    assert EVIDENCE_PAGE_BASE == 0
    assert evidence_page_index(59) == 59
    assert display_page(59) == 60


def test_words_normalises_numbers_and_hyphenation() -> None:
    assert words("Net income: $5,363 and inter-\nnational 12.5%") == [
        "net",
        "income",
        "5363",
        "and",
        "international",
        "12.5",
    ]


def test_compact_ignores_spaces_and_punctuation() -> None:
    assert compact("Net income (loss)") == compact("Netincome(loss)") == "netincomeloss"


def test_evidence_match_survives_glued_words() -> None:
    page = "Cash flows from operating activities Net income (loss) $ (1,319,907) $ 2,214,380"
    glued = "Cashflowsfromoperatingactivities Netincome(loss) $ (1,319,907) $ 2,214,380"
    assert evidence_match(glued, page) == 1.0
    assert evidence_match("Totally different text about something else entirely", page) < 0.2
    assert evidence_match("", page) == 0.0
    assert evidence_match("ab", "xxabxx") == 1.0 and evidence_match("ab", "xxxx") == 0.0


def test_evidence_match_separates_neighbouring_pages() -> None:
    page_a = "Consolidated balance sheets assets cash 452,030 liabilities payable 100,200"
    page_b = "Notes to the financial statements revenue recognition policy leases 9,999"
    evidence = "Consolidated balance sheets assets cash 452,030"
    assert evidence_match(evidence, page_a) >= MATCH_THRESHOLD
    assert evidence_match(evidence, page_b) < MATCH_THRESHOLD


def test_similarity_and_printed_page() -> None:
    assert similarity("a b c", "a b c") == 1.0
    assert similarity("a b", "c d") == 0.0
    assert detect_printed_page("text\nmore text\n 45 \n") == "45"
    assert detect_printed_page("text\nPage 12") == "12"
    assert detect_printed_page("no number here\nat all") is None
    assert detect_printed_page("") is None


def test_pdf_page_index_matches_the_chunk_page(tmp_path: Path) -> None:
    pymupdf = pytest.importorskip("pymupdf")  # group ml only: skipped in CI
    from fa.rag.chunking import PageContent, chunk_page, header_for
    from fa.rag.pdf_extract import extract_page

    document = pymupdf.open()
    for text in ("first page alpha", "second page beta", "third page gamma"):
        document.new_page().insert_text((72, 72), " ".join([text] * 6))
    found = {}
    for index, page in enumerate(document):
        content = extract_page(page)
        assert isinstance(content, PageContent)
        chunks = chunk_page(content, header_for("ACME", "ACME_2022_10K", index), "plain", len)
        found[index] = " ".join(t for _, t in chunks)
    assert "alpha" in found[0] and "beta" in found[1] and "gamma" in found[2]
    assert "p.1]" in found[1].splitlines()[0]  # the header carries the 0-based index


@pytest.mark.slow
def test_dev_evidence_is_on_the_indexed_page() -> None:
    """On the real PDFs, at least 95 % of the dev evidence texts are on the page the data gives."""
    pq = pytest.importorskip("pyarrow.parquet")
    folder = ROOT / "data" / "processed" / "financebench"
    if not (folder / "pages.parquet").is_file():
        pytest.skip("run `uv run poe ingest-pdfs` first")
    pages = {
        (r["doc_name"], r["page_index"]): r["text"]
        for r in pq.read_table(folder / "pages.parquet").to_pylist()
    }
    questions = [
        q for q in pq.read_table(folder / "questions.parquet").to_pylist() if q["split"] == "dev"
    ]
    evidence = [e for q in questions for e in json.loads(q["evidence"])]
    assert len(evidence) == 61  # 50 dev questions, 61 evidence items (manifest_p2.json)
    ok = [
        evidence_match(
            e["evidence_text"], pages[(e["doc_name"], evidence_page_index(e["evidence_page_num"]))]
        )
        >= MATCH_THRESHOLD
        for e in evidence
    ]
    assert sum(ok) / len(ok) >= 0.95, f"only {sum(ok)}/{len(ok)} evidence texts found on their page"
    # the other convention (1-based) must not work: that is what makes the test a real check
    shifted = [
        evidence_match(
            e["evidence_text"], pages.get((e["doc_name"], e["evidence_page_num"] - 1), "")
        )
        >= MATCH_THRESHOLD
        for e in evidence
    ]
    assert sum(shifted) / len(shifted) < 0.5

"""PyMuPDF side of the ingestion: one PDF page to a `PageContent` (offline, group `ml`).

PyMuPDF is AGPL: this module is never imported by the served API.
"""

from fa.rag.chunking import (
    NUMERIC_HEAVY,
    PageContent,
    Table,
    clean_table,
    is_real_table,
    numeric_density,
    page_title,
    rows_from_words,
)


def _inside(word: tuple, box: tuple[float, float, float, float]) -> bool:
    x, y = (word[0] + word[2]) / 2, (word[1] + word[3]) / 2
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def extract_page(page) -> PageContent:  # noqa: ANN001 (pymupdf.Page, imported lazily by callers)
    """Plain text always; tables and row-wise body only for pages that hold many numbers."""
    text = page.get_text("text")
    if numeric_density(text) < NUMERIC_HEAVY:
        return PageContent(text=text, body=text, tables=[])
    tables: list[Table] = []
    boxes: list[tuple[float, float, float, float]] = []
    for found in page.find_tables().tables:
        table = clean_table(found.extract())
        if is_real_table(table):
            tables.append(table)
            boxes.append(tuple(found.bbox))
    words = [w for w in page.get_text("words") if not any(_inside(w, b) for b in boxes)]
    body = "\n".join(rows_from_words((w[0], w[1], w[2], w[3], w[4]) for w in words))
    return PageContent(text=text, body=body, tables=tables, title=page_title(body))

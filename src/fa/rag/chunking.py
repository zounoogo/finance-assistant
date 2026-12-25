"""Chunking of PDF pages: `plain` windows and `table`-aware blocks. Pure Python (no PyMuPDF).

Every chunk starts with a context header `[<company> | <doc_name> | p.<page>]` that is part of the
indexed text: the questions almost always name the company and the year, and without the header
the reports are confused with one another. Sizes are measured with a `count` function (the
SentencePiece model of the encoder in the pipeline, a word counter in the tests).

Plain: windows of about `TARGET_TOKENS` body tokens with an overlap, never across a page.
Table: each detected table is rendered as Markdown and kept whole, or split by groups of rows that
repeat the column header row; the text outside the tables is chunked like plain text.
"""

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache

Count = Callable[[str], int]
Table = list[list[str]]

TARGET_TOKENS = 260  # body tokens of a plain window (the header adds about 20: 250-300 in all)
OVERLAP_TOKENS = 40
MAX_TOKENS = 300  # hard cap of a plain chunk, header included
MAX_TABLE_TOKENS = 400  # hard cap of a table chunk, header included (the encoder keeps 512)
MIN_PAGE_WORDS = 5  # pages with fewer words (blank, image only) give no chunk

_OPENERS = {"$", "€", "£", "(", "US$", "$(", "(€", "($"}
_CLOSERS = {")", "%", ")%", "%)"}
_YEAR = re.compile(r"(?:19|20)\d{2}|fy\s?\d{2,4}", re.IGNORECASE)
_NUMERIC_LINE = re.compile(r"[\$€£\(\)\d,.\-—–%\s]+")
NUMERIC_HEAVY = 0.15  # share of numeric-only lines above which a page is searched for tables


def header_for(company: str, doc_name: str, page: int) -> str:
    return f"[{company} | {doc_name} | p.{page}]"


def numeric_density(text: str) -> float:
    """Share of the non-empty lines that hold only numbers and currency or percent signs."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return 0.0
    return sum(bool(_NUMERIC_LINE.fullmatch(line)) for line in lines) / len(lines)


# --- plain ---------------------------------------------------------------------------------------


def chunk_plain(
    text: str,
    header: str,
    count: Count,
    target: int = TARGET_TOKENS,
    overlap: int = OVERLAP_TOKENS,
    max_tokens: int = MAX_TOKENS,
) -> list[str]:
    """Windows of `target` body tokens over the words of one page; consecutive windows overlap."""
    words = text.split()
    if len(words) < MIN_PAGE_WORDS:
        return []
    word_count = lru_cache(maxsize=None)(count)
    budget = max(min(target, max_tokens - count(header)), 1)
    sizes = [word_count(w) for w in words]
    spans: list[tuple[int, int]] = []
    start, n = 0, len(words)
    while start < n:
        end, used = start, 0
        while end < n and used + sizes[end] <= budget:
            used += sizes[end]
            end += 1
        end = max(end, start + 1)  # a single word larger than the budget still makes a chunk
        spans.append((start, end))
        if end >= n:
            break
        back, kept = end, 0
        while back > start + 1 and kept + sizes[back - 1] <= overlap:
            kept += sizes[back - 1]
            back -= 1
        start = back if back > start else end
    return [f"{header}\n{' '.join(words[s:e])}" for s, e in spans]


# --- tables --------------------------------------------------------------------------------------


def _cell(value: str | None) -> str:
    return " ".join((value or "").split())


def clean_table(raw: Sequence[Sequence[str | None]]) -> Table:
    """Tidy a table extracted from a PDF: symbols glued to numbers, empty cells and rows out.

    PDF cells often hold a lone "$" or ")" next to the number it belongs to, and spanned cells leave
    empty cells between values. Newlines inside a cell become spaces.
    """
    rows = [[_cell(c) for c in row] for row in raw]
    for row in rows:
        for j, value in enumerate(row):
            if value in _OPENERS:
                nxt = next((k for k in range(j + 1, len(row)) if row[k]), None)
                if nxt is not None:
                    row[nxt], row[j] = value + row[nxt], ""
            elif value in _CLOSERS:
                prev = next((k for k in range(j - 1, -1, -1) if row[k]), None)
                if prev is not None:
                    row[prev], row[j] = row[prev] + value, ""
    # Spanned cells leave empty cells between the values, and not at the same place in every row:
    # keep the label, then the values left to right, so that the columns line up.
    rows = [[row[0], *(c for c in row[1:] if c)] for row in rows if any(row)]
    if not rows:
        return []
    width = max(len(row) for row in rows)
    return [row + [""] * (width - len(row)) for row in rows]


def is_real_table(table: Table) -> bool:
    """At least two rows and two columns with content: a lone line or column is plain text."""
    return len(table) >= 2 and len(table[0]) >= 2


def header_row_count(table: Table) -> int:
    """1, or 2 when the second row only holds years ("| (in millions) | 2019 | 2018 |"):
    both rows are then repeated in every chunk, otherwise the later chunks lose their years."""
    if len(table) > 2:
        values = [cell for cell in table[1][1:] if cell]
        if values and all(_YEAR.fullmatch(cell) for cell in values):
            return 2
    return 1


def _markdown_row(row: Sequence[str]) -> str:
    return "| " + " | ".join(cell.replace("|", "/") for cell in row) + " |"


def _separator(columns: int) -> str:
    return "|" + "|".join(["---"] * columns) + "|"


def chunk_table(
    table: Table, header: str, count: Count, max_tokens: int = MAX_TABLE_TOKENS, title: str = ""
) -> list[str]:
    """The table as Markdown in one chunk, or in groups of rows that repeat the first row.

    `title` (the first lines of the page, for instance "Consolidated Statement of Cash Flows") goes
    under the header of every chunk: the table itself rarely says what it is.
    """
    if not table:
        return []
    header = f"{header}\n{title}" if title else header
    columns = len(table[0])
    n_head = header_row_count(table)
    head = [_markdown_row(table[0]), _separator(columns)]
    head += [_markdown_row(row) for row in table[1:n_head]]
    body = [_markdown_row(row) for row in table[n_head:]]
    fixed = count(header) + count("\n".join(head))
    chunks: list[list[str]] = []
    current: list[str] = []
    used = fixed
    for line in body:
        size = count(line)
        if current and used + size > max_tokens:
            chunks.append(current)
            current, used = [], fixed
        current.append(line)
        used += size
    if current or not chunks:
        chunks.append(current)
    return ["\n".join([header, *head, *lines]) for lines in chunks]


def table_fits(
    table: Table, header: str, count: Count, max_tokens: int = MAX_TABLE_TOKENS, title: str = ""
) -> bool:
    """False when one row alone overflows a chunk (a cell that holds a whole column or a paragraph):
    grouping by rows cannot cut it, so the caller keeps its text as plain windows instead."""
    header = f"{header}\n{title}" if title else header
    head = [_markdown_row(table[0]), _separator(len(table[0]))]
    fixed = count(header) + count("\n".join(head))
    return all(count(_markdown_row(row)) + fixed <= max_tokens for row in table[1:]) and (
        count(_markdown_row(table[0])) + fixed <= max_tokens
    )


# --- page ----------------------------------------------------------------------------------------

TITLE_LINES = 5
TITLE_CHARS = 240


def page_title(body: str) -> str:
    """The first lines of a page body (no "Table of Contents"), which usually name its table."""
    lines = [
        line.strip()
        for line in body.splitlines()
        if line.strip() and "table of contents" not in line.lower()
    ]
    return " ".join(lines[:TITLE_LINES])[:TITLE_CHARS]


@dataclass(frozen=True)
class PageContent:
    """What the extraction gives for one page."""

    text: str  # the page text as PyMuPDF reads it (plain variant)
    body: str  # the text outside the detected tables, one visual row per line (table variant)
    tables: list[Table]
    title: str = ""  # first lines of the body, repeated in the table chunks


def chunk_page(page: PageContent, header: str, variant: str, count: Count) -> list[tuple[str, str]]:
    """The chunks of a page as (kind, text) pairs, `kind` being "text" or "table"."""
    if variant == "plain":
        return [("text", t) for t in chunk_plain(page.text, header, count)]
    if variant != "table":
        raise ValueError(f"unknown chunking variant {variant!r}")
    chunks = [("text", t) for t in chunk_plain(page.body, header, count)]
    for table in page.tables:
        if table and table_fits(table, header, count, title=page.title):
            chunks += [("table", t) for t in chunk_table(table, header, count, title=page.title)]
        else:  # a row too big to be cut: the text of the table is kept as plain windows
            flat = "\n".join(" ".join(cell for cell in row if cell) for row in table)
            chunks += [("text", t) for t in chunk_plain(flat, header, count)]
    return chunks


# --- visual rows ---------------------------------------------------------------------------------

Word = tuple[float, float, float, float, str]  # x0, y0, x1, y1, text
GAP_FACTOR = 1.5  # a horizontal gap above this many line heights separates two columns


def rows_from_words(words: Iterable[Word]) -> list[str]:
    """Group words into visual rows (same baseline), columns separated by " | " after wide gaps.

    PDF text extraction emits table cells one per line; a row is rebuilt from the vertical position.
    """
    ordered = sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    rows: list[list[Word]] = []
    for word in ordered:
        centre, height = (word[1] + word[3]) / 2, max(word[3] - word[1], 1.0)
        if rows:
            last = rows[-1]
            last_centre = sum((w[1] + w[3]) / 2 for w in last) / len(last)
            if abs(centre - last_centre) <= 0.5 * height:
                last.append(word)
                continue
        rows.append([word])
    lines = []
    for row in rows:
        row.sort(key=lambda w: w[0])
        parts = [row[0][4]]
        for previous, word in zip(row, row[1:], strict=False):
            gap = word[0] - previous[2]
            height = max(word[3] - word[1], 1.0)
            parts.append((" | " if gap > GAP_FACTOR * height else " ") + word[4])
        lines.append("".join(parts))
    return lines

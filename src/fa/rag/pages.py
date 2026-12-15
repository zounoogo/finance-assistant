"""Page text helpers: normalisation, evidence matching, printed page numbers. Pure Python.

`evidence_match` is the criterion that settles the 0/1 page convention of FinanceBench
(`evidence_page_num`) on the real PDF text (decision 0008): the share of the evidence character
8-grams found in a page, after keeping only lowercase letters and digits. Spaces, punctuation,
hyphenation and thousands separators therefore do not matter: the dataset's `evidence_text` has
glued words ("Netincome(loss)") where the PDF has spaces.
"""

import re

_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_HYPHEN_BREAK = re.compile(r"-\s*\n\s*")
_ALNUM = re.compile(r"[a-z0-9]")
_WORD = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_PRINTED = re.compile(r"^(?:page\s+)?(\d{1,4})$", re.IGNORECASE)

# Convention settled on the real PDFs (decision 0008): `evidence_page_num` is the 0-based index of
# the page in the PDF, exactly what PyMuPDF numbers `doc[i]`. Chunks use the same index as `page`.
EVIDENCE_PAGE_BASE = 0


def evidence_page_index(evidence_page_num: int) -> int:
    """0-based PDF page index of an evidence item."""
    return evidence_page_num - EVIDENCE_PAGE_BASE


def display_page(page: int) -> int:
    """1-based number of a chunk page, for people (a PDF viewer shows 1 for the first page)."""
    return page + 1


MATCH_THRESHOLD = 0.90  # share of the evidence 8-grams found in the page
GRAM = 8


def words(text: str) -> list[str]:
    """Lowercase words and numbers; "5,363" becomes "5363" and "inter-\\nnational" one word."""
    text = _HYPHEN_BREAK.sub("", text.replace("­", "")).lower()
    return _WORD.findall(_THOUSANDS.sub("", text))


def compact(text: str) -> str:
    """Lowercase letters and digits only: "Net income (loss)" and "Netincome(loss)" are equal."""
    return "".join(_ALNUM.findall(text.replace("\u00ad", "").lower()))


def _grams(text: str) -> list[str]:
    return [text[i : i + GRAM] for i in range(max(len(text) - GRAM + 1, 1))]


def evidence_match(evidence_text: str, page_text: str) -> float:
    """Share (0 to 1) of the evidence 8-grams found in the page; 0 for an empty evidence."""
    evidence = compact(evidence_text)
    if not evidence:
        return 0.0
    page = compact(page_text)
    if len(evidence) < GRAM:
        return float(evidence in page)
    page_grams = set(_grams(page))
    grams = _grams(evidence)
    return sum(gram in page_grams for gram in grams) / len(grams)


def word_match(evidence_text: str, page_text: str) -> float:
    """Share of the evidence words found in the page: the first criterion tried (decision 0008).

    Kept to document why it was replaced: the dataset evidence has glued words that never match.
    """
    evidence = words(evidence_text)
    if not evidence:
        return 0.0
    page = set(words(page_text))
    return sum(word in page for word in evidence) / len(evidence)


def similarity(a: str, b: str) -> float:
    """Jaccard similarity of the word sets of two texts (used to compare a full page to a page)."""
    set_a, set_b = set(words(a)), set(words(b))
    if not set_a and not set_b:
        return 1.0
    return len(set_a & set_b) / len(set_a | set_b)


def detect_printed_page(text: str, scan_lines: int = 4) -> str | None:
    """The page number printed on the page, from its last lines ("45" or "Page 45"), if any."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in reversed(lines[-scan_lines:]):
        found = _PRINTED.match(line)
        if found:
            return found.group(1)
    return None

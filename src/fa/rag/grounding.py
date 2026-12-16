"""Numeric grounding, without any LLM: every number of the answer must be written in one of the
cited passages.

Numbers are compared after normalisation (thousands separators, decimal comma or point, currency
and percent signs, parentheses for negatives). The check is strict on purpose: a computed ratio or
a change of unit (millions to billions) is reported as ungrounded, even when it is right.
"""

import re
from collections.abc import Iterable
from decimal import Decimal, InvalidOperation

from fa.rag.schemas import Passage

_SPACES = "   "
# French writes thousands with spaces; in English a space always separates two numbers.
_NUMBER = {
    "en": re.compile(r"\d+(?:[.,]\d+)*"),
    "fr": re.compile(rf"\d{{1,3}}(?:[ {_SPACES}]\d{{3}})+(?:[.,]\d+)?(?!\d)|\d+(?:[.,]\d+)*"),
}
_THOUSANDS = {",": re.compile(r"\d{1,3}(?:,\d{3})+"), ".": re.compile(r"\d{1,3}(?:\.\d{3})+")}
_FORMS = re.compile(r"\b(?:10-[KQ]|8-K)\b", re.IGNORECASE)
_MARKERS = re.compile(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]")  # "[1]", "[1, 3]"
_FISCAL_YEAR = re.compile(r"\bFY\s?((?:20)?\d{2})\b", re.IGNORECASE)
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_SIGNS = "$€£" + _SPACES + " "


def _canonical(token: str, language: str) -> str:
    """One spelling per value: "1,234.50" and "1 234,5" (French) both give "1234.5"."""
    token = re.sub(rf"[ {_SPACES}]", "", token)
    if "," in token and "." in token:  # the last separator is the decimal one
        decimal = "," if token.rfind(",") > token.rfind(".") else "."
        token = token.replace("." if decimal == "," else ",", "").replace(decimal, ".")
    elif "," in token:
        thousands = language == "en" and _THOUSANDS[","].fullmatch(token)
        thousands = thousands or token.count(",") > 1
        token = token.replace(",", "" if thousands else ".")
    elif "." in token:
        grouped = language == "fr" and _THOUSANDS["."].fullmatch(token)
        if grouped or token.count(".") > 1:
            token = token.replace(".", "")
    try:
        return format(Decimal(token).normalize(), "f")
    except InvalidOperation:
        return token


def _is_negative(text: str, start: int, end: int) -> bool:
    """ "-1,234", "-$5" or an amount in parentheses, as accounting tables write losses."""
    before = text[:start].rstrip(_SIGNS)
    after = text[end:].lstrip(_SIGNS + "%")
    if before.endswith("(") and after.startswith(")"):
        return True
    if not before.endswith(("-", "−")):
        return False
    return len(before) == 1 or not before[-2].isalnum()  # not a range such as "2018-2019"


def extract_numbers(text: str, language: str) -> list[tuple[str, str, bool]]:
    """(as written, canonical absolute value, negative) for every number of the text.

    A number glued after letters is part of a name ("Q2", "A320") and is skipped."""
    text = _FISCAL_YEAR.sub(lambda m: f"FY {m[1] if len(m[1]) == 4 else '20' + m[1]}", text)
    found = []
    for match in _NUMBER[language].finditer(text):
        start, end = match.span()
        if start and text[start - 1].isalpha():
            continue
        value = _canonical(match[0], language)
        found.append((match[0], value, _is_negative(text, start, end)))
    return found


def ungrounded_numbers(answer: str, cited: Iterable[Passage], language: str) -> list[str]:
    """The numbers of the answer, as written, that no cited passage contains.

    Years of the cited report's name count as written, and company names and form names ("3M",
    "10-K") are not read as figures. A positive number may match a negative one ("an outflow of
    1,234" for "(1,234)"); a negative number needs a negative one."""
    cited = list(cited)
    answer = _FORMS.sub(" ", _MARKERS.sub(" ", answer))
    positive: set[str] = set()
    negative: set[str] = set()
    for passage in cited:
        if passage.company:
            answer = re.sub(re.escape(passage.company), " ", answer, flags=re.IGNORECASE)
        for _, value, is_negative in extract_numbers(passage.text, language):
            positive.add(value)
            if is_negative:
                negative.add(value)
        positive.update(_YEAR.findall((passage.doc or "").replace("_", " ")))
    missing = [
        written
        for written, value, is_negative in extract_numbers(answer, language)
        if value not in (negative if is_negative else positive)
    ]
    return list(dict.fromkeys(missing))

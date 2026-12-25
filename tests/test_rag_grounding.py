"""Numeric grounding without any LLM."""

import pytest

from fa.rag.grounding import extract_numbers, ungrounded_numbers
from fa.rag.schemas import Passage


def passage(text: str, doc: str | None = None, company: str | None = None) -> Passage:
    return Passage(doc_id="p", text=text, doc=doc, company=company)


def values(text: str, language: str = "en") -> list[str]:
    return [value for _, value, _ in extract_numbers(text, language)]


def test_english_separators() -> None:
    assert values("$1,577 and 12.50% of 3,000,000.5") == ["1577", "12.5", "3000000.5"]
    assert values("In 2018 500 employees") == ["2018", "500"]


def test_french_separators() -> None:
    assert values("12 500,50 € et 1.500 puis 3,5 %", "fr") == ["12500.5", "1500", "3.5"]


def test_names_are_not_numbers_and_fiscal_years_are() -> None:
    assert values("Q2 of the A320 in FY2022 and FY23") == ["2022", "2023"]


@pytest.mark.parametrize("answer", ["1,577", "$1577", "1,577.0 million", "USD 1,577"])
def test_same_value_written_differently_is_grounded(answer: str) -> None:
    assert ungrounded_numbers(answer, [passage("Capex | (1,577) |")], "en") == []


def test_negative_needs_a_negative_in_the_passage() -> None:
    assert ungrounded_numbers("-42", [passage("profit 42")], "en") == ["42"]
    assert ungrounded_numbers("-42", [passage("loss (42)")], "en") == []
    assert ungrounded_numbers("an outflow of 42", [passage("flows (42)")], "en") == []


def test_ranges_are_not_negative() -> None:
    assert ungrounded_numbers("2018-2019", [passage("in 2018 and 2019")], "en") == []


def test_computed_or_rescaled_figures_are_ungrounded() -> None:
    cited = [passage("Net sales 32,765 million; 2017: 31,657 million")]
    assert ungrounded_numbers("Sales grew 3.5% to $32.8 billion", cited, "en") == ["3.5", "32.8"]


def test_citation_markers_company_names_and_forms_are_ignored() -> None:
    cited = [passage("Sales were 10 million", doc="3M_2018_10K", company="3M")]
    answer = "According to the 3M 10-K for 2018, sales were 10 million [1, 2]."
    assert ungrounded_numbers(answer, cited, "en") == []


def test_without_a_cited_passage_every_number_is_ungrounded() -> None:
    assert ungrounded_numbers("It is 7, then 7 again.", [], "en") == ["7"]
    assert ungrounded_numbers("No figure here.", [], "en") == []

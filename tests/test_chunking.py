import pytest

from fa.rag.chunking import (
    MIN_PAGE_WORDS,
    PageContent,
    chunk_page,
    chunk_plain,
    chunk_table,
    clean_table,
    header_for,
    header_row_count,
    is_real_table,
    numeric_density,
    page_title,
    rows_from_words,
)


def count(text: str) -> int:
    """One token per whitespace-separated word: enough to test sizes."""
    return len(text.split())


HEADER = header_for("ACME", "ACME_2022_10K", 7)  # 3 words


def test_header_format() -> None:
    assert HEADER == "[ACME | ACME_2022_10K | p.7]"


# --- plain ---------------------------------------------------------------------------------------


def test_plain_windows_respect_the_cap_and_carry_the_header() -> None:
    text = " ".join(f"w{i}" for i in range(1000))
    chunks = chunk_plain(text, HEADER, count, target=100, overlap=20, max_tokens=110)
    assert len(chunks) > 5
    for chunk in chunks:
        assert chunk.startswith(HEADER + "\n")
        assert count(chunk) <= 110  # header included


def test_plain_windows_overlap_and_cover_the_page() -> None:
    words = [f"w{i}" for i in range(500)]
    chunks = chunk_plain(" ".join(words), HEADER, count, target=100, overlap=20, max_tokens=200)
    bodies = [c.split("\n", 1)[1].split() for c in chunks]
    assert bodies[0][0] == "w0" and bodies[-1][-1] == "w499"
    covered = {w for body in bodies for w in body}
    assert covered == set(words)
    for a, b in zip(bodies, bodies[1:], strict=False):
        assert set(a) & set(b), "consecutive windows must overlap"
        assert b[0] != a[0]  # always moves forward


def test_plain_budget_accounts_for_a_long_header() -> None:
    long_header = "[" + " ".join(["x"] * 40) + "]"
    chunks = chunk_plain(" ".join(["a"] * 300), long_header, count, target=100, max_tokens=60)
    assert all(count(c) <= 60 for c in chunks)


def test_plain_short_or_empty_pages_give_no_chunk() -> None:
    assert chunk_plain("", HEADER, count) == []
    assert chunk_plain("one two", HEADER, count) == []
    assert len(chunk_plain(" ".join(["w"] * MIN_PAGE_WORDS), HEADER, count)) == 1


def test_plain_single_huge_word_still_progresses() -> None:
    chunks = chunk_plain(
        "a b c d e " + "x" * 50, HEADER, lambda t: len(t), target=10, max_tokens=300
    )
    assert chunks  # no infinite loop


# --- tables --------------------------------------------------------------------------------------


def test_clean_table_merges_symbols_and_drops_empty_cells() -> None:
    raw = [
        ["(Millions)", "", "", "2018", "", "2017"],
        ["Net income", "$", None, "5,363", "", "4,869"],
        ["Cost\nof sales", "", "", "(370", ")", ""],
        ["", "", "", "", "", ""],
    ]
    assert clean_table(raw) == [
        ["(Millions)", "2018", "2017"],
        ["Net income", "$5,363", "4,869"],
        ["Cost of sales", "(370)", ""],
    ]


def test_clean_table_edge_cases() -> None:
    assert clean_table([]) == []
    assert clean_table([[None, ""]]) == []
    assert clean_table([["a"], ["b", "c"]]) == [["a", ""], ["b", "c"]]  # ragged rows are padded
    # values staggered over different columns line up after the label
    staggered = [
        ["Regulated", "", "$", "3,538", "", "2,868"],
        ["Total", "12,617", "", "11,141", "", ""],
    ]
    assert clean_table(staggered) == [
        ["Regulated", "$3,538", "2,868"],
        ["Total", "12,617", "11,141"],
    ]


def test_is_real_table() -> None:
    assert not is_real_table([["only one row", "x"]])
    assert not is_real_table([["a"], ["b"]])
    assert is_real_table([["a", "b"], ["c", "d"]])


def _table(rows: int) -> list[list[str]]:
    return [["(Millions)", "2018", "2017"]] + [
        [f"Item {i}", f"{i},000", f"{i},500"] for i in range(rows)
    ]


def test_small_table_is_one_markdown_chunk() -> None:
    (chunk,) = chunk_table(_table(3), HEADER, count)
    lines = chunk.splitlines()
    assert lines[0] == HEADER
    assert lines[1] == "| (Millions) | 2018 | 2017 |"
    assert lines[2] == "|---|---|---|"
    assert lines[-1] == "| Item 2 | 2,000 | 2,500 |"


def test_large_table_is_split_by_rows_repeating_the_column_header() -> None:
    chunks = chunk_table(_table(60), HEADER, count, max_tokens=60)
    assert len(chunks) > 3
    seen = []
    for chunk in chunks:
        assert count(chunk) <= 60
        assert "| (Millions) | 2018 | 2017 |" in chunk and "|---|---|---|" in chunk
        seen += [line for line in chunk.splitlines() if line.startswith("| Item")]
    assert seen == [f"| Item {i} | {i},000 | {i},500 |" for i in range(60)]  # every row, in order


def test_year_row_is_repeated_with_the_column_header() -> None:
    table = [["", "Year Ended", ""], ["(in millions)", "2019", "2018"]]
    table += [[f"Item {i}", f"{i}00", f"{i}50"] for i in range(40)]
    chunks = chunk_table(table, HEADER, count, max_tokens=60)
    assert len(chunks) > 3
    for chunk in chunks:
        assert "|  | Year Ended |  |" in chunk and "| (in millions) | 2019 | 2018 |" in chunk
    items = [line for c in chunks for line in c.splitlines() if line.startswith("| Item")]
    assert len(items) == 40


def test_second_row_with_labels_is_not_a_header_row() -> None:
    table = [["", "2019", "2018"], ["Revenue", "10", "9"], ["Cost", "5", "4"]]
    assert header_row_count(table) == 1


def test_table_title_goes_under_the_header_and_pipes_are_escaped() -> None:
    table = [["a|b", "c"], ["d", "e"]]
    (chunk,) = chunk_table(table, HEADER, count, title="Consolidated Statement of Cash Flows")
    assert chunk.splitlines()[:2] == [HEADER, "Consolidated Statement of Cash Flows"]
    assert "| a/b | c |" in chunk


# --- page ----------------------------------------------------------------------------------------


def test_chunk_page_variants() -> None:
    text = " ".join(f"w{i}" for i in range(50))
    page = PageContent(text=text, body="intro " * 10, tables=[_table(2)], title="Title here")
    plain = chunk_page(page, HEADER, "plain", count)
    assert {kind for kind, _ in plain} == {"text"}
    table = chunk_page(page, HEADER, "table", count)
    assert [kind for kind, _ in table] == ["text", "table"]
    assert "Title here" in table[1][1]
    with pytest.raises(ValueError, match="unknown chunking variant"):
        chunk_page(page, HEADER, "other", count)


def test_table_with_a_row_too_big_to_cut_becomes_plain_windows() -> None:
    giant = " ".join(f"g{i}" for i in range(900))  # a cell that holds a whole column
    table = [["label", "value"], [giant, "1"], ["other", "2"]]
    page = PageContent(text="x", body="", tables=[table], title="")
    chunks = chunk_page(page, HEADER, "table", count)
    assert {kind for kind, _ in chunks} == {"text"}
    assert all(count(text) <= 300 for _, text in chunks)
    assert "g899" in " ".join(text for _, text in chunks)  # nothing is lost


def test_page_title_skips_table_of_contents() -> None:
    body = "Table of Contents\n3M Company\nConsolidated Statement of Cash Flows\nYears ended\nmore"
    assert page_title(body) == "3M Company Consolidated Statement of Cash Flows Years ended more"
    assert page_title("") == ""


def test_numeric_density() -> None:
    assert numeric_density("") == 0.0
    assert numeric_density("Revenue\n$\n5,363\n(370)\n12.5%") == pytest.approx(0.8)
    assert numeric_density("A long sentence about nothing.\nAnother one.") == 0.0


# --- visual rows ---------------------------------------------------------------------------------


def test_rows_from_words_rebuilds_a_table_row() -> None:
    # one row of a table (label, then two values far to the right) and a following row
    words = [
        (10, 100, 60, 110, "Net"),
        (65, 100, 100, 110, "income"),
        (300, 101, 330, 111, "5,363"),
        (400, 100, 430, 110, "4,869"),
        (10, 120, 60, 130, "Sales"),
        (300, 120, 330, 130, "9,000"),
    ]
    assert rows_from_words(words) == ["Net income | 5,363 | 4,869", "Sales | 9,000"]


def test_rows_from_words_orders_words_by_position() -> None:
    words = [(50, 10, 80, 20, "world"), (10, 10, 40, 20, "hello")]
    assert rows_from_words(words) == ["hello world"]
    assert rows_from_words([]) == []
